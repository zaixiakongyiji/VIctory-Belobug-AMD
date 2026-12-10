//! 主程序 1.0.2.1 围栏忙等（`+0x4FB0AD0`）拦截：保留即时比较与 64 次短自旋，
//! 未就绪时转入 `WaitOnAddress` 阻塞等待，由围栏推进时的 `WakeByAddressAll` 唤醒；
//! 遇到非常规描述符、非默认比较器或哨兵值 `u64::MAX` 时无缝回退至原始函数跳板。

#[cfg(windows)]
use std::ffi::c_void;
#[cfg(windows)]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// 等待 `address` 处 `size` 字节值偏离 `*compare` 的宿主回调函数签名。
#[cfg(windows)]
pub type WaitOnAddressFn = unsafe fn(*const c_void, *const c_void, usize, u32) -> bool;

/// 1.0.2.1 围栏等待函数入口偏移及 16 字节原始序言（不含 RIP 相对指令）。
const FENCE_WAIT_RVA: usize = 0x4FB_0AD0;
const FENCE_WAIT_PROLOGUE: [u8; 16] = [
    0x41, 0x57, // push r15
    0x41, 0x56, // push r14
    0x41, 0x55, // push r13
    0x41, 0x54, // push r12
    0x56, // push rsi
    0x57, // push rdi
    0x55, // push rbp
    0x53, // push rbx
    0x48, 0x83, 0xEC, 0x58, // sub rsp, 0x58
];

/// 默认回绕比较辅助函数偏移，用于运行时校验描述符是否走标准路径。
const DEFAULT_COMPARE_RVA: usize = 0x10_A330;

/// 围栏虚表中 `GetGpuAddress` 槽位偏移（槽 12 = `+0x60`）。
#[cfg(windows)]
const VTABLE_GPU_ADDRESS_OFFSET: usize = 0x60;

/// 转入 `WaitOnAddress` 前的短自旋迭代次数与单次阻塞超时（毫秒）。
#[cfg(windows)]
const SPIN_ITERS: usize = 64;
#[cfg(windows)]
const WAIT_TIMEOUT_MS: u32 = 1;

const JUMP_LEN: usize = 14;
const TRAMPOLINE_LEN: usize = FENCE_WAIT_PROLOGUE.len() + JUMP_LEN;

#[cfg(windows)]
#[repr(C)]
struct FenceDesc {
    context: usize,
    compare: usize,
}

#[cfg(windows)]
static FENCE_WAIT_ORIG: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static DEFAULT_COMPARE: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static WAIT_FN: AtomicUsize = AtomicUsize::new(0);

#[cfg(windows)]
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static FAST_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static SPIN_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static WAKE_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static TIMEOUT_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// 与主程序默认比较器一致的 56 位有符号差值回绕判断。
#[inline]
pub fn fence_reached(observed: u64, expected: u64) -> bool {
    observed.wrapping_sub(expected) & 0x0080_0000_0000_0000 == 0
}

/// 校验镜像尺寸是否覆盖目标入口序言及默认比较器偏移。
fn image_fits_at(size: usize, wait_rva: usize, default_compare_rva: usize) -> bool {
    wait_rva
        .checked_add(FENCE_WAIT_PROLOGUE.len())
        .is_some_and(|end| end <= size)
        && default_compare_rva
            .checked_add(1)
            .is_some_and(|end| end <= size)
}

/// 编码 14 字节 RIP 相对间接绝对跳转（`jmp qword ptr [rip+0]; dq to`）。
fn jump_bytes(to: usize) -> [u8; JUMP_LEN] {
    let mut j = [0xff, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    j[6..].copy_from_slice(&(to as u64).to_le_bytes());
    j
}

/// 构造跳板字节序列：16 字节原序言 + 跳回 `return_to` 的 14 字节绝对跳转。
fn build_trampoline_bytes(return_to: usize) -> [u8; TRAMPOLINE_LEN] {
    let mut buf = [0u8; TRAMPOLINE_LEN];
    buf[..FENCE_WAIT_PROLOGUE.len()].copy_from_slice(&FENCE_WAIT_PROLOGUE);
    buf[FENCE_WAIT_PROLOGUE.len()..].copy_from_slice(&jump_bytes(return_to));
    buf
}

/// 构造入口补丁字节序列：14 字节绝对跳转 + 2 字节 `nop` 填满 16 字节原序言。
fn build_entry_patch(target: usize) -> [u8; FENCE_WAIT_PROLOGUE.len()] {
    let mut patch = [0x90u8; FENCE_WAIT_PROLOGUE.len()];
    patch[..JUMP_LEN].copy_from_slice(&jump_bytes(target));
    patch
}

#[cfg(windows)]
extern "system" fn fence_wait_detour(
    obj: *const c_void,
    expected: u64,
    desc: *const FenceDesc,
    mode: u8,
) {
    let fallback = || {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        type Original = unsafe extern "system" fn(*const c_void, u64, *const FenceDesc, u8);
        // SAFETY: 安装拦截入口前已按 Release 发布原始跳板地址，ABI 与当前入口一致。
        let original: Original =
            unsafe { std::mem::transmute(FENCE_WAIT_ORIG.load(Ordering::Acquire)) };
        // SAFETY: 按原调用参数透传给原始跳板。
        unsafe { original(obj, expected, desc, mode) };
    };

    if obj.is_null() || desc.is_null() {
        return fallback();
    }
    // SAFETY: 主程序在等待期间传入有效的只读描述符指针。
    let desc_ref = unsafe { &*desc };
    if desc_ref.context != 0 || desc_ref.compare != DEFAULT_COMPARE.load(Ordering::Acquire) {
        return fallback();
    }

    type GetAddress = unsafe extern "system" fn(*const c_void) -> u64;
    // SAFETY: 围栏对象首字段为虚表指针，槽 12（+0x60）返回 64 位围栏值内存地址。
    let get_address: GetAddress = unsafe {
        let vtable = *obj.cast::<*const usize>();
        if vtable.is_null() {
            return fallback();
        }
        let slot = *vtable.add(VTABLE_GPU_ADDRESS_OFFSET / size_of::<usize>());
        if slot == 0 {
            return fallback();
        }
        std::mem::transmute(slot)
    };
    // SAFETY: 虚表槽位指向当前围栏对象的 `GetGpuAddress` 方法。
    let addr = unsafe { get_address(obj) };
    if addr == 0 || (addr & 7) != 0 {
        return fallback();
    }

    // SAFETY: 围栏对象在等待期间拥有该 8 字节对齐的 64 位原子值。
    let value = unsafe { &*(addr as *const AtomicU64) };
    let mut observed = value.load(Ordering::Acquire);
    if observed == u64::MAX {
        return fallback();
    }
    if fence_reached(observed, expected) {
        FAST_HITS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    for _ in 0..SPIN_ITERS {
        std::hint::spin_loop();
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return fallback();
        }
        if fence_reached(observed, expected) {
            SPIN_HITS.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }

    let wait_raw = WAIT_FN.load(Ordering::Acquire);
    if wait_raw == 0 {
        return fallback();
    }
    // SAFETY: 安装阶段按 Release 发布 `WaitOnAddressFn` 函数指针。
    let wait_fn: WaitOnAddressFn = unsafe { std::mem::transmute(wait_raw) };

    loop {
        // SAFETY: `addr` 为对齐的 8 字节围栏值，`observed` 为当前栈上 8 字节快照。
        let woken = unsafe {
            wait_fn(
                addr as *const c_void,
                (&raw const observed).cast(),
                size_of::<u64>(),
                WAIT_TIMEOUT_MS,
            )
        };
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return fallback();
        }
        if fence_reached(observed, expected) {
            let hit = if woken { &WAKE_HITS } else { &TIMEOUT_HITS };
            let hits = hit.fetch_add(1, Ordering::Relaxed) + 1;
            if hits == 1 || (hits >= 64 && hits.is_power_of_two()) || hits.is_multiple_of(4096) {
                tracing::info!(
                    fast_hits = FAST_HITS.load(Ordering::Relaxed),
                    spin_hits = SPIN_HITS.load(Ordering::Relaxed),
                    wake_hits = WAKE_HITS.load(Ordering::Relaxed),
                    timeout_hits = TIMEOUT_HITS.load(Ordering::Relaxed),
                    timeouts = TIMEOUTS.load(Ordering::Relaxed),
                    fallbacks = FALLBACKS.load(Ordering::Relaxed),
                    "fence wait: 围栏等待拦截计数"
                );
            }
            return;
        }
        if !woken {
            TIMEOUTS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// 在给定偏移安装 W^X 跳板与围栏等待拦截（供生产入口与单元测试复用）。
///
/// # Safety
/// `base..base + size` 必须是保持映射的镜像内存，且此时尚无线程执行目标代码。
#[cfg(windows)]
unsafe fn apply_at(
    base: usize,
    size: usize,
    wait_rva: usize,
    default_compare_rva: usize,
    wait_fn: WaitOnAddressFn,
) -> crate::frame_rate::Patched {
    use crate::frame_rate::Patched;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if !image_fits_at(size, wait_rva, default_compare_rva) {
        return Patched::Failed("outside the image");
    }

    let at = base + wait_rva;
    // SAFETY: 偏移与长度已经过边界检查，且此时无线程执行镜像代码。
    let found = unsafe { std::slice::from_raw_parts(at as *const u8, FENCE_WAIT_PROLOGUE.len()) };
    if found != FENCE_WAIT_PROLOGUE {
        tracing::warn!(
            site = format_args!("{:#x}", wait_rva),
            "fence wait: 入口序言字节不匹配，跳过安装"
        );
        return Patched::Differs;
    }

    // 先以 PAGE_READWRITE 分配独立跳板页，写入后再切换为 PAGE_EXECUTE_READ（W^X）。
    // SAFETY: 新分配的私有 RW 页，进程期内由跳板独占持有。
    let trampoline = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            64,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        )
    }
    .cast::<u8>();
    if trampoline.is_null() {
        tracing::warn!("fence wait: 跳板页 VirtualAlloc 失败");
        return Patched::Failed("VirtualAlloc failed");
    }

    let trampoline_bytes = build_trampoline_bytes(at + FENCE_WAIT_PROLOGUE.len());
    let mut trampoline_old = 0u32;
    // SAFETY: 写入独立跳板页后收紧为只读可执行并刷新指令缓存。
    unsafe {
        std::ptr::copy_nonoverlapping(trampoline_bytes.as_ptr(), trampoline, trampoline_bytes.len());
        if VirtualProtect(
            trampoline.cast(),
            trampoline_bytes.len(),
            PAGE_EXECUTE_READ,
            &mut trampoline_old,
        ) == 0
        {
            VirtualFree(trampoline.cast(), 0, MEM_RELEASE);
            tracing::warn!("fence wait: 跳板页 VirtualProtect(RX) 失败");
            return Patched::Failed("VirtualProtect failed for trampoline");
        }
        FlushInstructionCache(GetCurrentProcess(), trampoline.cast(), trampoline_bytes.len());
    }

    DEFAULT_COMPARE.store(base + default_compare_rva, Ordering::Release);
    WAIT_FN.store(wait_fn as usize, Ordering::Release);
    FENCE_WAIT_ORIG.store(trampoline as usize, Ordering::Release);

    let patch = build_entry_patch(fence_wait_detour as *const () as usize);
    let mut old = 0u32;
    // SAFETY: 目标位于已映射镜像内且无并发执行线程，修改后恢复原页保护并刷新指令缓存。
    unsafe {
        if VirtualProtect(
            at as *const _,
            patch.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) == 0
        {
            VirtualFree(trampoline.cast(), 0, MEM_RELEASE);
            tracing::warn!("fence wait: 入口页 VirtualProtect 失败");
            return Patched::Failed("VirtualProtect failed for fence wait hook");
        }
        std::ptr::copy_nonoverlapping(patch.as_ptr(), at as *mut u8, patch.len());
        VirtualProtect(at as *const _, patch.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, patch.len());
    }
    tracing::info!(
        site = format_args!("{:#x}", wait_rva),
        "fence wait: 已安装 WaitOnAddress 围栏等待拦截"
    );
    Patched::Done
}

/// 为 1.0.2.1 主程序安装 `+0x4FB0AD0` 围栏等待拦截。
///
/// # Safety
/// `base` 处大小为 `size` 字节的镜像必须保持映射且尚未启动任何主程序线程，
/// `wait_fn` 在整个进程生命周期内保持有效。
#[cfg(windows)]
pub unsafe fn apply(
    base: usize,
    size: usize,
    wait_fn: WaitOnAddressFn,
) -> crate::frame_rate::Patched {
    // SAFETY: 由调用方保证镜像映射及单线程安装前提。
    unsafe { apply_at(base, size, FENCE_WAIT_RVA, DEFAULT_COMPARE_RVA, wait_fn) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_reached_uses_56_bit_wrapping_comparison() {
        assert!(fence_reached(42, 42));
        assert!(fence_reached(43, 42));
        assert!(!fence_reached(41, 42));
        assert!(fence_reached(1, u64::MAX - 1));
        assert!(!fence_reached(0x0080_0000_0000_0000, 0));
        assert!(fence_reached(0x007F_FFFF_FFFF_FFFF, 0));
        assert!(!fence_reached(0, 1));
    }

    #[test]
    fn trampoline_and_entry_patch_layouts_match_16_byte_prologue() {
        let return_to = 0x0000_7ff6_04fb_0ae0usize;
        let trampoline = build_trampoline_bytes(return_to);
        assert_eq!(&trampoline[..16], &FENCE_WAIT_PROLOGUE);
        assert_eq!(&trampoline[16..], &jump_bytes(return_to));

        let target = 0x0000_7ff7_1234_5678usize;
        let entry = build_entry_patch(target);
        assert_eq!(&entry[..14], &jump_bytes(target));
        assert_eq!(&entry[14..], &[0x90, 0x90]);
    }

    #[test]
    fn image_bounds_check_rejects_short_images() {
        assert!(!image_fits_at(0, FENCE_WAIT_RVA, DEFAULT_COMPARE_RVA));
        assert!(!image_fits_at(
            FENCE_WAIT_RVA + FENCE_WAIT_PROLOGUE.len() - 1,
            FENCE_WAIT_RVA,
            DEFAULT_COMPARE_RVA
        ));
        assert!(image_fits_at(
            FENCE_WAIT_RVA + FENCE_WAIT_PROLOGUE.len(),
            FENCE_WAIT_RVA,
            DEFAULT_COMPARE_RVA
        ));
    }

    #[cfg(windows)]
    mod win_tests {
        use super::*;
        use crate::frame_rate::Patched;
        use std::sync::{Arc, Mutex};

        static TEST_LOCK: Mutex<()> = Mutex::new(());
        static ORIG_CALLS: AtomicU64 = AtomicU64::new(0);

        #[repr(C)]
        struct FakeFence {
            vtable: usize,
            value: AtomicU64,
        }

        unsafe extern "system" fn fake_get_gpu_address(obj: *const c_void) -> u64 {
            // SAFETY: 测试内传入合法 `FakeFence` 指针。
            let fence = unsafe { &*obj.cast::<FakeFence>() };
            (&raw const fence.value) as u64
        }

        extern "system" fn record_orig_call() {
            ORIG_CALLS.fetch_add(1, Ordering::AcqRel);
        }

        /// 解析真实 Windows `WaitOnAddress` / `WakeByAddressAll` 用于多线程唤醒测试。
        fn resolve_real_synch() -> (
            unsafe extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32,
            unsafe extern "system" fn(*const c_void),
        ) {
            use windows_sys::Win32::System::LibraryLoader::{
                GetModuleHandleA, GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA,
            };
            let dll = c"api-ms-win-core-synch-l1-2-0.dll";
            // SAFETY: 系统 API Set 符号解析。
            unsafe {
                let mut module = GetModuleHandleA(dll.as_ptr().cast());
                if module.is_null() {
                    module = LoadLibraryExA(
                        dll.as_ptr().cast(),
                        std::ptr::null_mut(),
                        LOAD_LIBRARY_SEARCH_SYSTEM32,
                    );
                }
                assert!(!module.is_null());
                type Raw = unsafe extern "system" fn() -> isize;
                let wait = GetProcAddress(module, c"WaitOnAddress".as_ptr().cast()).unwrap();
                let wake = GetProcAddress(module, c"WakeByAddressAll".as_ptr().cast()).unwrap();
                (
                    std::mem::transmute::<Raw, unsafe extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32>(wait),
                    std::mem::transmute::<Raw, unsafe extern "system" fn(*const c_void)>(wake),
                )
            }
        }

        unsafe fn real_wait_on_address(
            addr: *const c_void,
            cmp: *const c_void,
            size: usize,
            ms: u32,
        ) -> bool {
            let (wait, _) = resolve_real_synch();
            // SAFETY: 透传测试中的对齐 8 字节指针。
            unsafe { wait(addr, cmp, size, ms) != 0 }
        }

        /// 构造带标准 16 字节序言的测试函数页：原函数尾体调用 `record_orig_call` 并恢复栈帧返回。
        unsafe fn alloc_test_image(prologue: &[u8; 16]) -> *mut u8 {
            use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
                VirtualProtect,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;

            // SAFETY: 分配单页测试代码区，写入序言与尾体后切换为 RX。
            unsafe {
                let page =
                    VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                        .cast::<u8>();
                assert!(!page.is_null());

                // 尾体：`mov rax, record_orig_call; call rax; add rsp, 0x58; pop rbx..r15; ret`
                let mut body = Vec::new();
                body.extend([0x48, 0xb8]);
                body.extend((record_orig_call as *const () as u64).to_le_bytes());
                body.extend([0xff, 0xd0]); // call rax
                body.extend([
                    0x48, 0x83, 0xc4, 0x58, // add rsp, 0x58
                    0x5b, // pop rbx
                    0x5d, // pop rbp
                    0x5f, // pop rdi
                    0x5e, // pop rsi
                    0x41, 0x5c, // pop r12
                    0x41, 0x5d, // pop r13
                    0x41, 0x5e, // pop r14
                    0x41, 0x5f, // pop r15
                    0xc3, // ret
                ]);

                let entry = page.add(0x100);
                std::ptr::copy_nonoverlapping(prologue.as_ptr(), entry, prologue.len());
                std::ptr::copy_nonoverlapping(body.as_ptr(), entry.add(prologue.len()), body.len());

                let mut old = 0u32;
                assert_ne!(
                    VirtualProtect(page.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old),
                    0
                );
                FlushInstructionCache(GetCurrentProcess(), page.cast(), 0x1000);
                page
            }
        }

        #[test]
        fn prologue_mismatch_leaves_image_untouched() {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let mut wrong = FENCE_WAIT_PROLOGUE;
            wrong[0] = 0x90;
            // SAFETY: 独立测试页，校验字节不匹配时返回 Differs 且不改写内容。
            unsafe {
                let page = alloc_test_image(&wrong);
                let status = apply_at(page as usize, 0x1000, 0x100, 0x200, real_wait_on_address);
                assert_eq!(status, Patched::Differs);
                assert_eq!(std::slice::from_raw_parts(page.add(0x100), 16), &wrong);
                VirtualFree(page.cast(), 0, MEM_RELEASE);
            }
        }

        #[test]
        fn detour_falls_back_on_unsupported_descriptors_and_wakes_via_wait_on_address() {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            ORIG_CALLS.store(0, Ordering::SeqCst);

            let (_, wake) = resolve_real_synch();
            let mut vtable = [0usize; 16];
            vtable[VTABLE_GPU_ADDRESS_OFFSET / size_of::<usize>()] =
                fake_get_gpu_address as *const () as usize;

            type WaitFn = extern "system" fn(*const c_void, u64, *const FenceDesc, u8);

            // SAFETY: 独立测试页与堆上模拟围栏对象，测试结束前保持存活并释放。
            unsafe {
                let page = alloc_test_image(&FENCE_WAIT_PROLOGUE);
                let base = page as usize;
                let compare_addr = base + 0x200;
                let status = apply_at(base, 0x1000, 0x100, 0x200, real_wait_on_address);
                assert_eq!(status, Patched::Done);

                let hooked: WaitFn = std::mem::transmute(base + 0x100);
                let fence = Arc::new(FakeFence {
                    vtable: vtable.as_ptr() as usize,
                    value: AtomicU64::new(10),
                });
                let fence_ptr = Arc::as_ptr(&fence).cast::<c_void>();

                // 1. 空指针及非常规描述符（compare 不匹配 / context 非零 / 哨兵 u64::MAX）必须回退原始跳板。
                let ok_desc = FenceDesc {
                    context: 0,
                    compare: compare_addr,
                };
                hooked(std::ptr::null(), 10, &ok_desc, 0);
                assert_eq!(ORIG_CALLS.load(Ordering::Acquire), 1);

                hooked(fence_ptr, 10, std::ptr::null(), 0);
                assert_eq!(ORIG_CALLS.load(Ordering::Acquire), 2);

                let bad_compare = FenceDesc {
                    context: 0,
                    compare: compare_addr + 8,
                };
                hooked(fence_ptr, 10, &bad_compare, 0);
                assert_eq!(ORIG_CALLS.load(Ordering::Acquire), 3);

                let bad_context = FenceDesc {
                    context: 1,
                    compare: compare_addr,
                };
                hooked(fence_ptr, 10, &bad_context, 0);
                assert_eq!(ORIG_CALLS.load(Ordering::Acquire), 4);

                fence.value.store(u64::MAX, Ordering::Release);
                hooked(fence_ptr, 10, &ok_desc, 0);
                assert_eq!(ORIG_CALLS.load(Ordering::Acquire), 5);

                // 2. 已达标的常规路径命中快路径，不回退原函数。
                fence.value.store(15, Ordering::Release);
                hooked(fence_ptr, 15, &ok_desc, 0);
                assert_eq!(ORIG_CALLS.load(Ordering::Acquire), 5);

                // 3. 未达标时阻塞于 WaitOnAddress，后台推进围栏值并 WakeByAddressAll 唤醒。
                let before_wakes = WAKE_HITS.load(Ordering::Acquire);
                fence.value.store(20, Ordering::Release);
                let fence_bg = fence.clone();
                let waker = std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(8));
                    fence_bg.value.store(25, Ordering::Release);
                    wake((&raw const fence_bg.value).cast());
                });
                hooked(fence_ptr, 25, &ok_desc, 0);
                waker.join().unwrap();
                assert_eq!(ORIG_CALLS.load(Ordering::Acquire), 5);
                assert!(
                    WAKE_HITS.load(Ordering::Acquire) > before_wakes,
                    "应经由 WaitOnAddress + WakeByAddressAll 唤醒"
                );

                let trampoline = FENCE_WAIT_ORIG.swap(0, Ordering::SeqCst);
                if trampoline != 0 {
                    VirtualFree(trampoline as *mut c_void, 0, MEM_RELEASE);
                }
                VirtualFree(page.cast(), 0, MEM_RELEASE);
            }
        }
    }
}
