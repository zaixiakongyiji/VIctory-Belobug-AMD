//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Mutex<Vec<(u64, usize)>>,
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
    let _ = event;
}

#[cfg(windows)]
type WakeAddressFn = unsafe extern "system" fn(*const c_void);
#[cfg(windows)]
type WaitAddressFn = unsafe extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32;

#[cfg(windows)]
struct AddressWaitApi {
    wake: Option<WakeAddressFn>,
    wait: Option<WaitAddressFn>,
}

/// 动态解析 `api-ms-win-core-synch-l1-2-0.dll` 中的 `WakeByAddressAll` 与 `WaitOnAddress`，
/// 无需引入额外导入库或修改 `Cargo.toml`。
#[cfg(windows)]
fn address_wait_api() -> &'static AddressWaitApi {
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleHandleA, GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA,
    };

    static API: OnceLock<AddressWaitApi> = OnceLock::new();
    API.get_or_init(|| {
        let dll = c"api-ms-win-core-synch-l1-2-0.dll";
        // SAFETY: 传入以 NUL 结尾的系统 API Set 名称与导出符号名；已加载的系统模块在进程期内持续有效。
        unsafe {
            let mut module = GetModuleHandleA(dll.as_ptr().cast());
            if module.is_null() {
                module = LoadLibraryExA(
                    dll.as_ptr().cast(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                );
            }
            if module.is_null() {
                return AddressWaitApi {
                    wake: None,
                    wait: None,
                };
            }
            type RawProc = unsafe extern "system" fn() -> isize;
            AddressWaitApi {
                wake: GetProcAddress(module, c"WakeByAddressAll".as_ptr().cast())
                    .map(|p| std::mem::transmute::<RawProc, WakeAddressFn>(p)),
                wait: GetProcAddress(module, c"WaitOnAddress".as_ptr().cast())
                    .map(|p| std::mem::transmute::<RawProc, WaitAddressFn>(p)),
            }
        }
    })
}

/// 唤醒所有在 `addr` 上调用 `WaitOnAddress` 阻塞等待的线程。
pub(crate) fn wake_address(addr: *const c_void) {
    #[cfg(windows)]
    if let Some(wake) = address_wait_api().wake {
        // SAFETY: `addr` 为有效围栏值地址，仅作为内核等待键用于唤醒等待线程。
        unsafe { wake(addr) };
    }
    #[cfg(not(windows))]
    let _ = addr;
}

/// 等待 `address` 处 `size` 字节的值偏离 `*compare`，或在 `timeout_ms` 毫秒后超时返回。
/// 若宿主不支持 `WaitOnAddress`，安全退化为短休眠并返回 `false`。
///
/// # Safety
/// `address` 与 `compare` 在调用期间必须有效可读且满足 `size` 字节对齐，`size` 须为 1、2、4 或 8。
pub unsafe fn wait_on_address(
    address: *const c_void,
    compare: *const c_void,
    size: usize,
    timeout_ms: u32,
) -> bool {
    #[cfg(windows)]
    if let Some(wait) = address_wait_api().wait {
        // SAFETY: 调用方保证 `address` 与 `compare` 在调用期间有效、对齐且长度为 `size`。
        return unsafe { wait(address, compare, size, timeout_ms) != 0 };
    }
    #[cfg(not(windows))]
    let _ = (address, compare, size);
    std::thread::sleep(std::time::Duration::from_millis(u64::from(
        timeout_ms.max(1),
    )));
    false
}

/// 解析 `VICTORY_FENCE_WAIT` 开关：默认开启，仅 `"0"` / `"false"` / `"off"`（忽略大小写与首尾空白）关闭。
fn parse_fence_wait_enabled(value: Option<&str>) -> bool {
    let Some(raw) = value else {
        return true;
    };
    !matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "off"
    )
}

/// 是否启用主程序围栏忙等 `WaitOnAddress` 拦截（`VICTORY_FENCE_WAIT=0` 可关闭）。
pub fn fence_wait_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let val = std::env::var("VICTORY_FENCE_WAIT").ok();
        parse_fence_wait_enabled(val.as_deref())
    })
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}

/// 持有一次 COM 引用计数的轻量围栏保活句柄，防止异步队列等待/发信期间围栏被客体提前释放引发 UAF。
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct FenceRef(usize);

impl FenceRef {
    /// 增加 `this` 引用计数并返回保活句柄；空指针返回 `None`。
    ///
    /// # Safety
    /// 非空时 `this` 必须指向当前存活的 `Fence` 对象。
    #[inline]
    pub(crate) unsafe fn retain(this: This) -> Option<Self> {
        if this.is_null() {
            return None;
        }
        object::add_ref(this);
        Some(Self(this as usize))
    }

    #[inline]
    fn as_this(&self) -> This {
        self.0 as This
    }

    #[inline]
    pub(crate) fn completed(&self) -> u64 {
        completed(self.as_this())
    }

    #[inline]
    pub(crate) fn set(&self, value: u64) {
        set(self.as_this(), value);
    }
}

impl Clone for FenceRef {
    #[inline]
    fn clone(&self) -> Self {
        object::add_ref(self.as_this());
        Self(self.0)
    }
}

impl Drop for FenceRef {
    #[inline]
    fn drop(&mut self) {
        release(self.as_this());
    }
}

// SAFETY: `Fence` 内部状态均为原子计数或互斥锁保护，COM 引用计数操作线程安全。
unsafe impl Send for FenceRef {}
unsafe impl Sync for FenceRef {}
pub(crate) extern "system" fn completed(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
/// The title's `GetCompletedValue`.
extern "system" fn completed_called(this: This) -> u64 {
    let value = completed(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::polled(this as usize, value);
    value
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("an event asked for", this as usize, value);
    if event.is_null() {
        // With submissions sent to the card and not waited for
        // (`crate::host::late`) the signal may be behind them: they are
        // settled, which sets it.
        #[cfg(windows)]
        if crate::host::late() {
            drop(waiters);
            crate::queue::before_sync();
            crate::host::settle_for_fence();
            if fence.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
            tracing::warn!(value, "blocking fence wait not implemented");
            return E_NOTIMPL;
        }
        // shortcut: a null event means "block until reached"; nothing can
        // reach it while no GPU work runs, so fail instead of hanging.
        tracing::warn!(value, "blocking fence wait not implemented");
        return E_NOTIMPL;
    }
    waiters.push((value, event as usize));
    S_OK
}
/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("a fence set", this as usize, value);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    fence.value.store(value, Ordering::Release);
    wake_address((&raw const fence.value).cast());
    waiters.retain(|&(wanted, event)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
        }
        !reached
    });
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    let _called = crate::timeline::span("a fence set");
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    #[cfg(windows)]
    crate::queue::release_held(false);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed_called as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 9, std::ptr::null_mut()), E_NOTIMPL);
        // The title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // A new wait after a rewind uses the current fence value.
        assert_eq!(signal(f, 2), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 2);
        assert_eq!(wait(f, 4, event), S_OK);
        // SAFETY: the event is still live.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
        assert_eq!(signal(f, 4), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "system" fn(This) -> u32;
        type Release = extern "system" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence_wait_switch_defaults_on_and_disables_explicitly() {
        assert!(parse_fence_wait_enabled(None));
        assert!(parse_fence_wait_enabled(Some("")));
        assert!(parse_fence_wait_enabled(Some("1")));
        assert!(parse_fence_wait_enabled(Some("true")));
        assert!(!parse_fence_wait_enabled(Some("0")));
        assert!(!parse_fence_wait_enabled(Some(" 0 ")));
        assert!(!parse_fence_wait_enabled(Some("false")));
        assert!(!parse_fence_wait_enabled(Some("FALSE")));
        assert!(!parse_fence_wait_enabled(Some("off")));
        assert!(!parse_fence_wait_enabled(Some("Off")));
    }

    #[cfg(windows)]
    #[test]
    fn signal_wakes_thread_blocked_on_wait_on_address() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let addr = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        let signal_fn = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        let entered = Arc::new(AtomicBool::new(false));
        let entered_bg = entered.clone();

        let waiter = std::thread::spawn(move || {
            let expected = 1u64;
            // SAFETY: `addr` 指向活体 `Fence.value`（8 字节对齐），在 join 前保持有效。
            let atomic = unsafe { &*(addr as *const AtomicU64) };
            entered_bg.store(true, Ordering::Release);
            let mut woken_by_address = false;
            while atomic.load(Ordering::Acquire) < 2 {
                // SAFETY: `addr` 与 `expected` 均为 8 字节对齐可读地址。
                if unsafe {
                    wait_on_address(
                        addr as *const c_void,
                        (&raw const expected).cast(),
                        size_of::<u64>(),
                        200,
                    )
                } {
                    woken_by_address = true;
                }
            }
            (atomic.load(Ordering::Acquire), woken_by_address)
        });

        while !entered.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert_eq!(signal_fn(f, 2), S_OK);

        let (final_val, woken) = waiter.join().unwrap();
        assert_eq!(final_val, 2);
        assert!(woken, "fence::signal 必须通过 WakeByAddressAll 及时唤醒 WaitOnAddress");
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence_ref_keeps_fence_alive_after_title_release() {
        type Release = extern "system" fn(This) -> u32;
        // 空指针安全返回 None。
        // SAFETY: 空指针分支直接返回 None。
        assert!(unsafe { FenceRef::retain(std::ptr::null()) }.is_none());

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0, &FENCE_IIDS[0], &mut f), S_OK);
        // SAFETY: `f` 为刚创建的存活围栏。
        let kept = unsafe { FenceRef::retain(f) }.expect("valid fence");
        let kept2 = kept.clone();
        assert_eq!(kept, kept2);
        // 客体释放其引用后，围栏仍由两个 FenceRef 保活（剩余计数 2）。
        assert_eq!(slot::<Release>(f, 0x10)(f), 2);
        assert_eq!(kept.completed(), 3);
        kept.set(11);
        assert_eq!(kept2.completed(), 11);
        drop(kept);
        assert_eq!(kept2.completed(), 11);
        drop(kept2);
    }
}
