//! The title's 16-bit-indexed range allocator (array at +0x908f020, slots
//! at +0x908eff0; build 1.0.2.1 image offsets): two load-time patches for
//! the long-session hang and -1 link crash.
//!
//! - +0xbc0380 checks a slot's A/B sizes without holding the allocator's
//!   recursive lock (+0x76b8e70, taken via +0x4b40 and released via
//!   +0x4d9dab0), then calls slot_free_a/slot_alloc_a (+0xbc04d0/+0xbc0530)
//!   and slot_free_b/slot_alloc_b (+0xbc05b0/+0xbc0670), each locking and
//!   unlocking around itself, and tail-calls +0xbc0750 (which also reads the
//!   slot before locking). Two workers racing on the same slot can both fail
//!   the size check and overwrite a live node in place, breaking the doubly
//!   linked lists into a cycle (watchdog hang at +0x2215c35) or a dangling -1
//!   link. Wrapping +0xbc0380 with +0x76b8e70 holds the lock across the whole
//!   sequence.
//! - +0xad52d0 (`is_free_node`) checks `cx >= [+0x908f02e]` and
//!   `cx != [+0x908f030]` and `cx != [+0x908f032]`, so 0xffff (-1) passes.
//!   Changing `je` (0x74) at +0xad52e2 to `jbe` (0x76) makes any index
//!   `>= [+0x908f030]` return false.

#[cfg(windows)]
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::resolution::Site;

/// `sub_140BC0380`: slot ensure/resize entry point, 15-byte prologue (no
/// RIP-relative instructions).
const SLOT_ENSURE: usize = 0xbc_0380;
const SLOT_ENSURE_PROLOGUE: [u8; 15] = [
    0x56, // push rsi
    0x57, // push rdi
    0x55, // push rbp
    0x53, // push rbx
    0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
    0x41, 0x8b, 0x68, 0x04, // mov ebp, dword ptr [r8+4]
    0x4c, 0x89, 0xc7, // mov rdi, r8
];

/// Recursive `sysCriticalSectionToken` guarding the range allocator and its
/// lock/unlock helpers.
const LOCK_OBJ: usize = 0x76b_8e70;
const LOCK_FN: usize = 0x4b40;
const UNLOCK_FN: usize = 0x4d9_dab0;

/// `cmp word ptr [rip+0x85b9d4e], cx; je +0xa` inside `is_free_node`
/// (`0x140AD52D0`), referencing `[+0x908f030]`.
const IS_FREE_NODE_HEAD_A: Site = Site {
    at: 0xad_52db,
    what: "range allocator is_free_node sentinel check",
    bytes: &[0x66, 0x39, 0x0d, 0x4e, 0x9d, 0x5b, 0x08, 0x74, 0x0a],
};
const IS_FREE_NODE_HEAD_A_FIXED: [u8; 9] =
    [0x66, 0x39, 0x0d, 0x4e, 0x9d, 0x5b, 0x08, 0x76, 0x0a];

const JUMP_LEN: usize = 14;
const TRAMPOLINE_LEN: usize = SLOT_ENSURE_PROLOGUE.len() + JUMP_LEN;

#[cfg(windows)]
type SlotEnsureFn = unsafe extern "system" fn(usize, u32, usize) -> usize;
#[cfg(windows)]
type LockFn = unsafe extern "system" fn(usize);

#[cfg(windows)]
static BASE: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);

#[cfg(windows)]
unsafe extern "system" fn wrapped_slot_ensure(this: usize, size: u32, slot: usize) -> usize {
    let base = BASE.load(Ordering::Acquire);
    let trampoline = TRAMPOLINE.load(Ordering::Acquire);
    // SAFETY: `BASE` and `TRAMPOLINE` are published with Release ordering before
    // the entry jump is installed, and target addresses were verified against the image.
    unsafe {
        let lock: LockFn = std::mem::transmute::<usize, LockFn>(base + LOCK_FN);
        let unlock: LockFn = std::mem::transmute::<usize, LockFn>(base + UNLOCK_FN);
        let orig: SlotEnsureFn = std::mem::transmute::<usize, SlotEnsureFn>(trampoline);
        let lock_obj = base + LOCK_OBJ;
        lock(lock_obj);
        let ret = orig(this, size, slot);
        unlock(lock_obj);
        ret
    }
}

/// 检查镜像大小是否覆盖 slot_ensure 挂钩所需的所有偏移范围。
fn image_fits_slot_ensure(size: usize) -> bool {
    let fits = |offset: usize, len: usize| offset.checked_add(len).is_some_and(|end| end <= size);
    fits(SLOT_ENSURE, SLOT_ENSURE_PROLOGUE.len())
        && fits(LOCK_OBJ, 32)
        && fits(LOCK_FN, 16)
        && fits(UNLOCK_FN, 16)
}

/// 编码 14 字节 RIP 相对间接绝对跳转（`jmp qword ptr [rip+0]; dq to`）。
fn jump_bytes(to: usize) -> [u8; JUMP_LEN] {
    let mut j = [0xff, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    j[6..].copy_from_slice(&(to as u64).to_le_bytes());
    j
}

/// 生成跳板字节序列：原始 15 字节序言 + 跳回 `return_to` 的 14 字节绝对跳转。
fn build_trampoline_bytes(return_to: usize) -> [u8; TRAMPOLINE_LEN] {
    let mut buf = [0u8; TRAMPOLINE_LEN];
    buf[..SLOT_ENSURE_PROLOGUE.len()].copy_from_slice(&SLOT_ENSURE_PROLOGUE);
    buf[SLOT_ENSURE_PROLOGUE.len()..].copy_from_slice(&jump_bytes(return_to));
    buf
}

/// 生成入口补丁字节序列：14 字节绝对跳转 + 1 字节 `nop` 填满 15 字节原序言。
fn build_entry_patch(target: usize) -> [u8; SLOT_ENSURE_PROLOGUE.len()] {
    let mut patch = [0x90u8; SLOT_ENSURE_PROLOGUE.len()];
    patch[..JUMP_LEN].copy_from_slice(&jump_bytes(target));
    patch
}

#[cfg(windows)]
unsafe fn hook_slot_ensure(base: usize, size: usize) -> crate::frame_rate::Patched {
    use crate::frame_rate::Patched;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if !image_fits_slot_ensure(size) {
        return Patched::Failed("outside the image");
    }

    let at = base + SLOT_ENSURE;
    // SAFETY: inside the mapped image (checked above); nothing runs yet.
    let found = unsafe { std::slice::from_raw_parts(at as *const u8, SLOT_ENSURE_PROLOGUE.len()) };
    if found != SLOT_ENSURE_PROLOGUE {
        tracing::warn!(
            site = format_args!("{:#x}", SLOT_ENSURE),
            "range allocator: slot ensure not hooked, unexpected bytes (another build?)"
        );
        return Patched::Differs;
    }

    // 先以 PAGE_READWRITE 分配跳板页，写入后再收紧为 PAGE_EXECUTE_READ（W^X）。
    // SAFETY: fresh anonymous RW page owned exclusively by this loader.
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
        tracing::warn!("range allocator: VirtualAlloc for trampoline failed");
        return Patched::Failed("VirtualAlloc failed");
    }

    let trampoline_bytes = build_trampoline_bytes(at + SLOT_ENSURE_PROLOGUE.len());
    let mut trampoline_old = 0u32;
    // SAFETY: `trampoline` is a 64-byte writable page; seal as RX and flush I-cache before use.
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
            tracing::warn!("range allocator: VirtualProtect RX failed for trampoline");
            return Patched::Failed("VirtualProtect failed for trampoline");
        }
        FlushInstructionCache(GetCurrentProcess(), trampoline.cast(), trampoline_bytes.len());
    }

    BASE.store(base, Ordering::Release);
    TRAMPOLINE.store(trampoline as usize, Ordering::Release);

    let patch = build_entry_patch(wrapped_slot_ensure as *const () as usize);

    let mut old = 0u32;
    // SAFETY: `at` is within the mapped image and nothing runs yet.
    unsafe {
        if VirtualProtect(
            at as *const _,
            patch.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) == 0
        {
            VirtualFree(trampoline.cast(), 0, MEM_RELEASE);
            tracing::warn!("range allocator: VirtualProtect failed for slot ensure hook");
            return Patched::Failed("VirtualProtect failed for slot ensure hook");
        }
        std::ptr::copy_nonoverlapping(patch.as_ptr(), at as *mut u8, patch.len());
        VirtualProtect(at as *const _, patch.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, patch.len());
    }
    tracing::info!(
        site = format_args!("{:#x}", SLOT_ENSURE),
        "range allocator: slot ensure wrapped with lock"
    );
    Patched::Done
}

#[cfg(windows)]
unsafe fn patch_is_free_node(base: usize, size: usize) {
    use crate::frame_rate::Patched;

    // SAFETY: caller's promise.
    let done = unsafe {
        crate::resolution::write(base, size, &IS_FREE_NODE_HEAD_A, &IS_FREE_NODE_HEAD_A_FIXED)
    };
    let offset = format!("{:#x}", IS_FREE_NODE_HEAD_A.at);
    match done {
        Patched::Done => {
            tracing::info!(site = %offset, "range allocator: is_free_node sentinel check patched");
        }
        Patched::Differs => {
            tracing::warn!(
                site = %offset,
                "range allocator: is_free_node not patched, unexpected bytes (another build?)"
            );
        }
        Patched::Failed(why) => {
            tracing::warn!(site = %offset, why, "range allocator: is_free_node not patched");
        }
    }
}

/// Applies the range-allocator race and sentinel fixes to the title image.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize) {
    // SAFETY: caller's promise.
    unsafe {
        let _ = hook_slot_ensure(base, size);
        patch_is_free_node(base, size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_free_node_patch_only_changes_je_to_jbe() {
        assert_eq!(IS_FREE_NODE_HEAD_A.bytes.len(), IS_FREE_NODE_HEAD_A_FIXED.len());
        assert_eq!(&IS_FREE_NODE_HEAD_A.bytes[..7], &IS_FREE_NODE_HEAD_A_FIXED[..7]);
        assert_eq!(IS_FREE_NODE_HEAD_A.bytes[7], 0x74);
        assert_eq!(IS_FREE_NODE_HEAD_A_FIXED[7], 0x76);
        assert_eq!(IS_FREE_NODE_HEAD_A.bytes[8], IS_FREE_NODE_HEAD_A_FIXED[8]);
        // 核验 cmp word ptr [rip+disp32], cx 指向 +0x908f030。
        let disp = i32::from_le_bytes(IS_FREE_NODE_HEAD_A.bytes[3..7].try_into().unwrap());
        let target = (IS_FREE_NODE_HEAD_A.at + 7) as i64 + i64::from(disp);
        assert_eq!(target, 0x0908_f030);
    }

    #[test]
    fn jump_bytes_encodes_rip_indirect_jump() {
        let addr = 0x0000_7ff6_1234_5678usize;
        let j = jump_bytes(addr);
        assert_eq!(&j[..6], &[0xff, 0x25, 0, 0, 0, 0]);
        assert_eq!(&j[6..], &(addr as u64).to_le_bytes());
    }

    #[test]
    fn trampoline_and_entry_patch_layouts_match_prologue() {
        let return_to = 0x0000_7ff6_00bc_038fusize;
        let trampoline = build_trampoline_bytes(return_to);
        assert_eq!(&trampoline[..15], &SLOT_ENSURE_PROLOGUE);
        assert_eq!(&trampoline[15..], &jump_bytes(return_to));

        let hook = 0x0000_7ff7_dead_beefusize;
        let entry = build_entry_patch(hook);
        assert_eq!(&entry[..14], &jump_bytes(hook));
        assert_eq!(entry[14], 0x90);
    }

    #[test]
    fn image_bounds_check_rejects_short_images() {
        assert!(!image_fits_slot_ensure(0));
        assert!(!image_fits_slot_ensure(SLOT_ENSURE + SLOT_ENSURE_PROLOGUE.len()));
        assert!(!image_fits_slot_ensure(LOCK_OBJ + 31));
        assert!(image_fits_slot_ensure(LOCK_OBJ + 32));
        assert!(image_fits_slot_ensure(0x0b00_0000));
    }

    #[cfg(windows)]
    #[test]
    fn hook_slot_ensure_rejects_undersized_image() {
        use crate::frame_rate::Patched;
        let dummy = [0u8; 64];
        // SAFETY: 尺寸检查会在任何指针解引用前直接返回 Failed。
        let status = unsafe { hook_slot_ensure(dummy.as_ptr() as usize, dummy.len()) };
        assert_eq!(status, Patched::Failed("outside the image"));
    }

    #[cfg(windows)]
    #[test]
    fn is_free_node_site_write_checks_bytes_before_patching() {
        use crate::frame_rate::Patched;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };

        // SAFETY: 独立测试页，先写入期望字节再转为 PAGE_EXECUTE_READ 模拟只读代码段。
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                .cast::<u8>();
            assert!(!page.is_null());
            let site = Site {
                at: 0x100,
                what: IS_FREE_NODE_HEAD_A.what,
                bytes: IS_FREE_NODE_HEAD_A.bytes,
            };
            std::ptr::copy_nonoverlapping(site.bytes.as_ptr(), page.add(0x100), site.bytes.len());
            let mut old = 0u32;
            assert_ne!(VirtualProtect(page.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old), 0);

            assert_eq!(
                crate::resolution::write(page as usize, 0x1000, &site, &IS_FREE_NODE_HEAD_A_FIXED),
                Patched::Done
            );
            assert_eq!(
                std::slice::from_raw_parts(page.add(0x100), IS_FREE_NODE_HEAD_A_FIXED.len()),
                &IS_FREE_NODE_HEAD_A_FIXED
            );
            // 二次补丁应因字节不匹配被拒绝。
            assert_eq!(
                crate::resolution::write(page as usize, 0x1000, &site, &IS_FREE_NODE_HEAD_A_FIXED),
                Patched::Differs
            );
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    #[cfg(windows)]
    #[test]
    fn wx_trampoline_executes_displaced_prologue_cleanly() {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        // 构造与 SLOT_ENSURE_PROLOGUE 栈帧完全匹配的尾体：返回 [r8+4] + edx。
        const BODY: [u8; 13] = [
            0x89, 0xe8, // mov eax, ebp
            0x01, 0xd0, // add eax, edx
            0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
            0x5b, // pop rbx
            0x5d, // pop rbp
            0x5f, // pop rdi
            0x5e, // pop rsi
            0xc3, // ret
        ];

        // SAFETY: 独立可执行页，测试 W^X 跳板与 15 字节原序言在本机 Windows 上可执行。
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                .cast::<u8>();
            assert!(!page.is_null());

            let body_ptr = page.add(0x100);
            std::ptr::copy_nonoverlapping(BODY.as_ptr(), body_ptr, BODY.len());
            let trampoline = build_trampoline_bytes(body_ptr as usize);
            std::ptr::copy_nonoverlapping(trampoline.as_ptr(), page, trampoline.len());

            let mut old = 0u32;
            assert_ne!(VirtualProtect(page.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old), 0);
            FlushInstructionCache(GetCurrentProcess(), page.cast(), 0x1000);

            let slot = [0u32, 42u32];
            let f: SlotEnsureFn = std::mem::transmute::<usize, SlotEnsureFn>(page as usize);
            let out = f(0, 7, slot.as_ptr() as usize);
            assert_eq!(out, 49);

            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }
}
