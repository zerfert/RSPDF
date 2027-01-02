use crate::engine::{
    AnnotationColor, AnnotationInfo, AnnotationKind, AnnotationStroke, Cancellation, Capabilities,
    CompressBatch, FormField, FormFieldKind, Frame, MAX_IMAGE_BYTES, MAX_OBJECT_TEXT_CHARS,
    MAX_PAGE_OBJECTS, Metadata, OcrWord, PageDimensions, PageObjectInfo, PageObjectKind,
    PdfDocument, PdfEngine, PdfError, TextAlign, TextFont, TextOverlay, image_dimensions, raster,
};
use crate::engine::{ObjectLayers, TextStyleEdit};
use crate::pdfium_loader::{Library, verify_library};
use crate::text::{MAX_CHARS_PER_PAGE, TextChar, TextPage, TextRect};
use std::cell::RefCell;
use std::ffi::{c_char, c_ulong, c_void};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::ptr::{NonNull, null, null_mut};
use std::rc::{Rc, Weak};
use std::sync::{
    Mutex, MutexGuard, TryLockError,
    atomic::{AtomicU64, Ordering},
};

#[cfg(windows)]
use crate::encode::encode_jpeg_memory;

/// JPEG recompression needs a platform encoder, which only Windows has so far.
#[cfg(not(windows))]
fn encode_jpeg_memory(_: i32, _: i32, _: &[u8], _: u8) -> Result<Vec<u8>, String> {
    Err("Image compression is not available on this platform yet".into())
}

type Handle = *mut c_void;
type Close = unsafe extern "system" fn(Handle);

#[repr(C)]
#[allow(dead_code)]
struct FileWrite {
    version: i32,
    write_block: unsafe extern "C" fn(*mut FileWrite, *const c_void, c_ulong) -> i32,
}

#[repr(C)]
#[allow(dead_code)]
struct CopyWriter<'a> {
    interface: FileWrite,
    writer: &'a mut dyn std::io::Write,
    error: Option<std::io::Error>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FsRectF {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FsPointF {
    x: f32,
    y: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FsMatrix {
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    e: f32,
    f: f32,
}

#[repr(C)]
struct JpegFileAccess {
    file_len: c_ulong,
    get_block: extern "C" fn(*mut c_void, c_ulong, *mut u8, c_ulong) -> i32,
    param: *mut c_void,
}

struct JpegSource<'a> {
    data: &'a [u8],
}

extern "C" fn jpeg_get_block(
    param: *mut c_void,
    position: c_ulong,
    buffer: *mut u8,
    size: c_ulong,
) -> i32 {
    if param.is_null() || buffer.is_null() || size == 0 {
        return 0;
    }
    // SAFETY: PDFium passes back the JpegSource pointer for this synchronous
    // load call while the slice it borrows stays alive.
    let source = unsafe { &*(param.cast::<JpegSource<'_>>()) };
    let start = position as usize;
    let end = start.saturating_add(size as usize);
    if end > source.data.len() {
        return 0;
    }
    // SAFETY: source range and destination buffer are valid for size bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(source.data.as_ptr().add(start), buffer, size as usize);
    }
    1
}

#[repr(C)]
struct FsQuadPointsF {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    x3: f32,
    y3: f32,
    x4: f32,
    y4: f32,
}

#[allow(dead_code)]
unsafe extern "C" fn write_copy_block(
    interface: *mut FileWrite,
    data: *const c_void,
    size: c_ulong,
) -> i32 {
    // SAFETY: PDFium receives CopyWriter's first field and calls synchronously
    // with a buffer valid for size bytes for the duration of this callback.
    let writer = unsafe { &mut *interface.cast::<CopyWriter<'_>>() };
    if writer.error.is_some() {
        return 0;
    }
    if size == 0 {
        return 1;
    }
    if data.is_null() || size as usize > isize::MAX as usize {
        writer.error = Some(std::io::Error::other("Invalid PDFium write block"));
        return 0;
    }
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size as usize) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        writer.writer.write_all(bytes)
    })) {
        Ok(Ok(())) => 1,
        Ok(Err(error)) => {
            writer.error = Some(error);
            0
        }
        Err(_) => {
            writer.error = Some(std::io::Error::other("PDF copy writer panicked"));
            0
        }
    }
}

// PDFium chromium/8206 public/fpdf_formfill.h. PDFium exports use
// FPDF_CALLCONV, but the embedder callbacks in this table use the C ABI.
type RectCallback = extern "C" fn(*mut FormInfo, Handle, f64, f64, f64, f64);
type IntCallback = extern "C" fn(*mut FormInfo, i32);

#[repr(C)]
struct FormTime([u16; 8]);

#[repr(C)]
struct FormInfo {
    version: i32,
    release: Option<extern "C" fn(*mut Self)>,
    invalidate: Option<RectCallback>,
    selected_rect: Option<RectCallback>,
    cursor: Option<IntCallback>,
    set_timer: Option<extern "C" fn(*mut Self, i32, Option<extern "C" fn(i32)>) -> i32>,
    kill_timer: Option<IntCallback>,
    local_time: Option<extern "C" fn(*mut Self) -> FormTime>,
    on_change: Option<extern "C" fn(*mut Self)>,
    get_page: Option<extern "C" fn(*mut Self, Handle, i32) -> Handle>,
    current_page: Option<extern "C" fn(*mut Self, Handle) -> Handle>,
    rotation: Option<extern "C" fn(*mut Self, Handle) -> i32>,
    named_action: Option<extern "C" fn(*mut Self, *const c_char)>,
    focus: Option<extern "C" fn(*mut Self, *const u16, u32, i32)>,
    uri: Option<extern "C" fn(*mut Self, *const c_char)>,
    goto: Option<extern "C" fn(*mut Self, i32, i32, *mut f32, i32)>,
    js_platform: Handle,
    xfa_disabled: i32,
    // Version 2 callbacks are null. These entries are all pointer-sized on Win64.
    optional_callbacks: [*const c_void; 17],
    active_page: Handle,
    active_index: i32,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::offset_of!(FormInfo, active_page) == 280);

impl FormInfo {
    fn for_page(page: Handle, index: i32) -> Self {
        extern "C" fn discard_rect(_: *mut FormInfo, _: Handle, _: f64, _: f64, _: f64, _: f64) {}
        extern "C" fn discard_int(_: *mut FormInfo, _: i32) {}
        extern "C" fn no_timer(_: *mut FormInfo, _: i32, _: Option<extern "C" fn(i32)>) -> i32 {
            0
        }
        extern "C" fn zero_rotation(_: *mut FormInfo, _: Handle) -> i32 {
            0
        }
        extern "C" fn fixed_time(_: *mut FormInfo) -> FormTime {
            FormTime([100, 0, 6, 1, 0, 0, 0, 0])
        }
        extern "C" fn discard_action(_: *mut FormInfo, _: *const c_char) {}
        extern "C" fn get_page(info: *mut FormInfo, _: Handle, index: i32) -> Handle {
            // SAFETY: PDFium receives the live, exclusively owned table for
            // synchronous rendering only. This reads private callback state.
            unsafe {
                if (*info).active_index == index {
                    (*info).active_page
                } else {
                    std::ptr::null_mut()
                }
            }
        }
        Self {
            version: 2,
            release: None,
            invalidate: Some(discard_rect),
            selected_rect: None,
            cursor: Some(discard_int),
            set_timer: Some(no_timer),
            kill_timer: Some(discard_int),
            local_time: Some(fixed_time),
            on_change: None,
            get_page: Some(get_page),
            current_page: None, // Only required with V8; the pinned build excludes it.
            rotation: Some(zero_rotation),
            named_action: Some(discard_action),
            focus: None,
            uri: None,
            goto: None,
            js_platform: std::ptr::null_mut(),
            xfa_disabled: 1,
            optional_callbacks: [null(); 17],
            active_page: page,
            active_index: index,
        }
    }
}

struct Session(unsafe extern "system" fn());

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: this session initialized PDFium and owns its lifetime.
        unsafe { (self.0)() };
    }
}

struct Resource(NonNull<c_void>, Close);

impl Resource {
    fn new(handle: Handle, close: Close, error: impl FnOnce() -> String) -> Result<Self, String> {
        NonNull::new(handle)
            .map(|h| Self(h, close))
            .ok_or_else(error)
    }

    fn get(&self) -> Handle {
        self.0.as_ptr()
    }
}

impl Drop for Resource {
    fn drop(&mut self) {
        // SAFETY: this handle came from the matching PDFium constructor.
        unsafe { (self.1)(self.get()) };
    }
}

macro_rules! symbol {
    ($library:expr, $name:ident, $type:ty) => {{
        let address = $library.symbol(
            const {
                match std::ffi::CStr::from_bytes_with_nul(
                    concat!(stringify!($name), "\0").as_bytes(),
                ) {
                    Ok(name) => name,
                    Err(_) => panic!("invalid export name"),
                }
            },
        );
        if address.is_null() {
            return Err(concat!("Missing PDFium export ", stringify!($name)).into());
        }
        // SAFETY: the loaded PDFium library provides the named function and
        // the signature comes from its public C API.
        unsafe { std::mem::transmute::<*const c_void, $type>(address) }
    }};
}

static LOCK: Mutex<()> = Mutex::new(());
pub(crate) struct Runtime {
    path: PathBuf,
    _session: Session,
    library: Library,
    _guard: MutexGuard<'static, ()>,
}

thread_local! {
    static RUNTIME: RefCell<Weak<Runtime>> = const { RefCell::new(Weak::new()) };
}

impl Runtime {
    fn get(path: &Path, cancel: &Cancellation) -> Result<Rc<Self>, PdfError> {
        cancel.check()?;
        if let Some(current) = RUNTIME.with(|slot| slot.borrow().upgrade()) {
            if current.path != path {
                return Err("The PDF worker already uses a different library".into());
            }
            return Ok(current);
        }
        let guard = loop {
            cancel.check()?;
            match LOCK.try_lock() {
                Ok(guard) => break guard,
                Err(TryLockError::WouldBlock) => {
                    std::thread::sleep(std::time::Duration::from_millis(10))
                }
                Err(TryLockError::Poisoned(_)) => {
                    return Err("PDFium worker state unavailable".into());
                }
            }
        };
        crate::startup_trace::mark("pdfium_verify_begin");
        let verified_file = verify_library(path).map_err(PdfError::from)?;
        crate::startup_trace::mark("pdfium_verified");
        crate::startup_trace::mark("pdfium_dll_load_begin");
        let library = Library::open(path)?;
        crate::startup_trace::mark("pdfium_dll_loaded");
        let init = symbol!(library, FPDF_InitLibrary, unsafe extern "system" fn());
        let destroy = symbol!(library, FPDF_DestroyLibrary, unsafe extern "system" fn());
        // SAFETY: guard grants exclusive process-wide access to PDFium.
        crate::startup_trace::mark("pdfium_init_begin");
        unsafe { init() };
        drop(verified_file);
        crate::startup_trace::mark("pdfium_init_end");
        let runtime = Rc::new(Self {
            path: path.to_owned(),
            _session: Session(destroy),
            library,
            _guard: guard,
        });
        RUNTIME.with(|slot| *slot.borrow_mut() = Rc::downgrade(&runtime));
        Ok(runtime)
    }
}

pub struct NativeEngine {
    dll: PathBuf,
}

impl NativeEngine {
    pub fn new(dll: impl Into<PathBuf>) -> Self {
        Self { dll: dll.into() }
    }

    /// Verifies the configured DLL without loading it.
    pub fn verify(&self) -> Result<(), String> {
        verify_library(&self.dll).map(drop)
    }

    /// Preloads the library for the auxiliary process, which is Windows-only.
    #[cfg(windows)]
    pub(crate) fn prepare(&self) -> Result<Rc<Runtime>, PdfError> {
        Runtime::get(&self.dll, &Cancellation::default())
    }
}

/// Members drop in declaration order. Keep the PDF bytes, DLL and exclusive
/// session alive through document destruction. A document stays on its worker.
pub struct NativeDocument {
    unlocked: bool,
    watermark: Option<(Resource, f64)>,
    handle: Resource,
    count: u32,
    copy: bool,
    editable: bool,
    annotate: bool,
    print: bool,
    print_high_quality: bool,
    revision: AtomicU64,
    _bytes: Vec<u8>,
    runtime: Rc<Runtime>,
}

impl PdfEngine for NativeEngine {
    type Document = NativeDocument;

    fn combine(
        &self,
        sources: &[(PathBuf, Vec<u32>)],
        writer: &mut dyn std::io::Write,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        self.combine_documents(
            sources
                .iter()
                .map(|(path, indices)| (self.open(path, cancel), indices.as_slice())),
            writer,
            cancel,
        )
    }

    fn open(&self, path: &Path, cancel: &Cancellation) -> Result<NativeDocument, PdfError> {
        self.open_local(path, None, cancel)
    }

    fn open_with_password(
        &self,
        path: &Path,
        password: &std::ffi::CStr,
        cancel: &Cancellation,
    ) -> Result<NativeDocument, PdfError> {
        self.open_local(path, Some(password), cancel)
    }
}

impl NativeEngine {
    pub(crate) fn combine_documents<'a>(
        &self,
        sources: impl ExactSizeIterator<Item = (Result<NativeDocument, PdfError>, &'a [u32])>,
        writer: &mut dyn std::io::Write,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        if sources.len() == 0 || sources.len() > 64 {
            return Err(PdfError::InvalidPage);
        }
        let mut documents = Vec::with_capacity(sources.len());
        let mut selections = Vec::with_capacity(sources.len());
        let mut total = 0usize;
        for (document, indices) in sources {
            let document = document?;
            let selected = document.validated_indices(indices)?;
            total = total.saturating_add(selected.len());
            if total > 100_000 {
                return Err(PdfError::InvalidPage);
            }
            documents.push(document);
            selections.push(selected);
        }
        let first = documents.first().ok_or(PdfError::InvalidPage)?;
        let library = &first.runtime.library;
        let create = symbol!(
            library,
            FPDF_CreateNewDocument,
            unsafe extern "system" fn() -> Handle
        );
        let close = symbol!(library, FPDF_CloseDocument, Close);
        let import = symbol!(
            library,
            FPDF_ImportPagesByIndex,
            unsafe extern "system" fn(Handle, Handle, *const i32, std::ffi::c_ulong, i32) -> i32
        );
        let save = symbol!(
            library,
            FPDF_SaveAsCopy,
            unsafe extern "system" fn(Handle, *mut FileWrite, c_ulong) -> i32
        );
        // SAFETY: creates an empty document owned by PDFium.
        let raw = unsafe { create() };
        if raw.is_null() {
            return Err(PdfError::Backend(
                "PDFium could not create the combined document".into(),
            ));
        }
        let combined = Resource::new(raw, close, || "Combined PDF unavailable".into())?;
        let mut inserted = 0i32;
        for (document, selected) in documents.iter().zip(selections.iter()) {
            cancel.check()?;
            // SAFETY: both handles are live; indices are validated for this
            // source; `inserted` is the current destination page count, so the
            // imported pages are appended in source order.
            let ok = unsafe {
                import(
                    combined.get(),
                    document.handle.get(),
                    selected.as_ptr(),
                    selected.len() as std::ffi::c_ulong,
                    inserted,
                )
            };
            inserted = inserted.saturating_add(selected.len() as i32);
            if ok == 0 {
                return Err(PdfError::Backend(format!(
                    "PDFium could not import pages into the combined PDF (error {})",
                    first.last_error()
                )));
            }
        }
        cancel.check()?;
        let mut target = CopyWriter {
            interface: FileWrite {
                version: 1,
                write_block: write_copy_block,
            },
            writer,
            error: None,
        };
        // SAFETY: combined document is live and the writer lives through the call.
        let ok = unsafe { save(combined.get(), &mut target.interface, 0) };
        if let Some(error) = target.error {
            return Err(PdfError::Access(format!(
                "Cannot write the combined PDF: {error}"
            )));
        }
        if ok == 0 {
            return Err(PdfError::Backend(format!(
                "PDFium could not save the combined PDF (error {})",
                first.last_error()
            )));
        }
        cancel.check()?;
        Ok(())
    }

    fn open_local(
        &self,
        path: &Path,
        password: Option<&std::ffi::CStr>,
        cancel: &Cancellation,
    ) -> Result<NativeDocument, PdfError> {
        cancel.check()?;
        let source = PathBuf::from(path);
        if source.as_os_str().to_string_lossy().starts_with(r"\\") {
            return Err("Expected a local PDF".into());
        }
        let file = std::fs::File::open(&source)
            .map_err(|error| PdfError::Access(format!("Cannot open PDF: {error}")))?;
        self.open_read_handle(file, password, cancel)
    }

    pub(crate) fn open_read_handle(
        &self,
        file: std::fs::File,
        password: Option<&std::ffi::CStr>,
        cancel: &Cancellation,
    ) -> Result<NativeDocument, PdfError> {
        cancel.check()?;
        const MAX_FILE: u64 = 256 * 1024 * 1024;
        let metadata = file
            .metadata()
            .map_err(|error| PdfError::Access(format!("Cannot access PDF: {error}")))?;
        if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_FILE {
            return Err(PdfError::InvalidDocument(
                "Unsupported PDF file size or type".into(),
            ));
        }
        let mut bytes = Vec::new();
        file.take(MAX_FILE + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| PdfError::Access(format!("Cannot read PDF: {error}")))?;
        if bytes.is_empty() || bytes.len() as u64 > MAX_FILE {
            return Err(PdfError::InvalidDocument(
                "Unsupported PDF file size".into(),
            ));
        }

        let runtime = Runtime::get(&self.dll, cancel)?;
        let library = &runtime.library;
        let load = symbol!(
            library,
            FPDF_LoadMemDocument64,
            unsafe extern "system" fn(*const u8, usize, *const c_char) -> Handle
        );
        let count = symbol!(
            library,
            FPDF_GetPageCount,
            unsafe extern "system" fn(Handle) -> i32
        );
        let permissions = symbol!(
            library,
            FPDF_GetDocPermissions,
            unsafe extern "system" fn(Handle) -> c_ulong
        );
        let close = symbol!(library, FPDF_CloseDocument, Close);
        let error = symbol!(
            library,
            FPDF_GetLastError,
            unsafe extern "system" fn() -> c_ulong
        );

        // SAFETY: guard serializes global PDFium state; the input bytes remain
        // alive until after the document is closed.
        unsafe {
            let raw = load(
                bytes.as_ptr(),
                bytes.len(),
                password.map_or(null(), std::ffi::CStr::as_ptr),
            );
            if raw.is_null() {
                let code = error();
                return Err(match code {
                    3 => PdfError::InvalidDocument("Invalid or damaged PDF".into()),
                    4 => PdfError::PasswordProtected,
                    5 => PdfError::Backend("Unsupported PDF security settings".into()),
                    code => {
                        PdfError::Backend(format!("PDFium could not open the PDF (error {code})"))
                    }
                });
            }
            let permissions = permissions(raw);
            // PDF permission bits: bit 4 (0x08) modify, bit 5 (0x10) copy,
            // bit 11 (0x400) assemble. Structural editing needs both modify and
            // assemble; encrypted documents expose the effective permissions.
            let copy = permissions & 0x10 != 0;
            let editable = password.is_none() && permissions & 0x408 == 0x408;
            // Permission bit 6 (0x20) authorizes adding or modifying annotations.
            let annotate = password.is_none() && permissions & 0x20 != 0;
            // PDF permission bit 3 (0x04) authorizes printing; bit 12 (0x800)
            // authorizes high-quality printing and only applies when printing
            // is allowed.
            let print = permissions & 0x04 != 0;
            let print_high_quality = print && permissions & 0x800 != 0;
            let handle = Resource::new(raw, close, || "PDFium document unavailable".into())?;
            let count = count(handle.get());
            if count <= 0 {
                return Err(PdfError::InvalidDocument(
                    "PDF contains no readable pages".into(),
                ));
            }
            cancel.check()?;
            Ok(NativeDocument {
                unlocked: password.is_some(),
                watermark: None,
                handle,
                count: count as u32,
                copy,
                editable,
                annotate,
                print,
                print_high_quality,
                revision: AtomicU64::new(0),
                _bytes: bytes,
                runtime,
            })
        }
    }
}

impl NativeDocument {
    pub(crate) fn import_read_file(
        &mut self,
        file: File,
        range: Option<&str>,
        indices: Option<&[u32]>,
        dest_index: u32,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        self.ensure_editable()?;
        if dest_index > self.count || (range.is_some() && indices.is_some()) {
            return Err(PdfError::InvalidPage);
        }
        // Validate a PDFium page range (1-based, e.g. "1-3,5") before calling
        // the C API so malformed ranges never reach PDFium.
        let range = match range {
            Some(text) => {
                if text.is_empty() || text.len() > 64 {
                    return Err(PdfError::InvalidPage);
                }
                for token in text.split(',') {
                    let token = token.trim();
                    let (start, end) = match token.split_once('-') {
                        Some((start, end)) => (start.trim(), Some(end.trim())),
                        None => (token, None),
                    };
                    let parse = |value: &str| -> Result<u32, PdfError> {
                        if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
                            return Err(PdfError::InvalidPage);
                        }
                        value.parse::<u32>().map_err(|_| PdfError::InvalidPage)
                    };
                    let start = parse(start)?;
                    if start == 0 {
                        return Err(PdfError::InvalidPage);
                    }
                    if let Some(end) = end {
                        let end = parse(end)?;
                        if end < start {
                            return Err(PdfError::InvalidPage);
                        }
                    }
                }
                Some(std::ffi::CString::new(text).map_err(|_| PdfError::InvalidPage)?)
            }
            None => None,
        };
        const MAX_SOURCE_FILE: u64 = 256 * 1024 * 1024;
        if !file.metadata().is_ok_and(|metadata| metadata.is_file()) {
            return Err(PdfError::InvalidDocument(
                "Expected a regular PDF source file".into(),
            ));
        }
        let mut bytes = Vec::new();
        file.take(MAX_SOURCE_FILE + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| PdfError::Access(format!("Cannot read source PDF: {error}")))?;
        if bytes.is_empty() || bytes.len() as u64 > MAX_SOURCE_FILE {
            return Err(PdfError::InvalidDocument(
                "Unsupported source PDF size".into(),
            ));
        }
        let library = &self.runtime.library;
        let load = symbol!(
            library,
            FPDF_LoadMemDocument64,
            unsafe extern "system" fn(*const u8, usize, *const c_char) -> Handle
        );
        let close = symbol!(library, FPDF_CloseDocument, Close);
        let page_count = symbol!(
            library,
            FPDF_GetPageCount,
            unsafe extern "system" fn(Handle) -> i32
        );
        let import = symbol!(
            library,
            FPDF_ImportPagesByIndex,
            unsafe extern "system" fn(Handle, Handle, *const i32, std::ffi::c_ulong, i32) -> i32
        );
        // SAFETY: bytes stay alive until the source document is closed below.
        let raw = unsafe { load(bytes.as_ptr(), bytes.len(), null()) };
        if raw.is_null() {
            return Err(PdfError::InvalidDocument(
                "Invalid or damaged source PDF".into(),
            ));
        }
        let source_doc = Resource::new(raw, close, || "Source PDF unavailable".into())?;
        // SAFETY: the source document handle is live.
        let available = unsafe { page_count(source_doc.get()) };
        if available <= 0 {
            return Err(PdfError::InvalidDocument(
                "Source PDF contains no readable pages".into(),
            ));
        }
        let available = available as u32;
        let selected: Vec<i32> = match (indices, &range) {
            (Some(list), _) => {
                if list.is_empty() || list.len() > 100_000 {
                    return Err(PdfError::InvalidPage);
                }
                let mut seen = std::collections::BTreeSet::new();
                let mut converted = Vec::with_capacity(list.len());
                for &index in list {
                    if index >= available || !seen.insert(index) {
                        return Err(PdfError::InvalidPage);
                    }
                    converted.push(i32::try_from(index).map_err(|_| PdfError::InvalidPage)?);
                }
                converted
            }
            (None, Some(_)) => Vec::new(),
            (None, None) => (0..available)
                .map(|index| i32::try_from(index).map_err(|_| PdfError::InvalidPage))
                .collect::<Result<_, _>>()?,
        };
        let dest = i32::try_from(dest_index).map_err(|_| PdfError::InvalidPage)?;
        let ok = if let Some(range) = &range {
            // FPDF_ImportPages(FPDF_DOCUMENT dest, FPDF_DOCUMENT src,
            // const char* pagerange, int index) -> FPDF_BOOL
            let import_range = symbol!(
                library,
                FPDF_ImportPages,
                unsafe extern "system" fn(Handle, Handle, *const c_char, i32) -> i32
            );
            // SAFETY: both documents are live, range is a NUL-terminated
            // string validated above, and dest is in 0..=count.
            unsafe { import_range(self.handle.get(), source_doc.get(), range.as_ptr(), dest) }
        } else {
            // SAFETY: both document handles are live; selected owns its i32
            // list; the destination index is in 0..=count.
            unsafe {
                import(
                    self.handle.get(),
                    source_doc.get(),
                    selected.as_ptr(),
                    selected.len() as std::ffi::c_ulong,
                    dest,
                )
            }
        };
        if ok == 0 {
            return Err(PdfError::Backend(format!(
                "PDFium could not import pages (error {})",
                self.last_error()
            )));
        }
        drop(source_doc);
        drop(bytes);
        self.refresh_count()?;
        cancel.check()?;
        Ok(())
    }

    /// Monotonic revision used to reject stale object references.
    pub fn generation(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    /// Marks a completed structural mutation as a new generation.
    pub fn bump_generation(&self) -> u64 {
        self.revision.fetch_add(1, Ordering::AcqRel) + 1
    }

    fn check_object_generation(&self, generation: u64) -> Result<(), PdfError> {
        if generation != self.generation() {
            return Err(PdfError::Backend(
                "The page changed; refresh the object selection".into(),
            ));
        }
        Ok(())
    }

    #[allow(dead_code)]
    fn draw_acroform(
        &self,
        page: &Resource,
        index: u32,
        bitmap: &Resource,
        [x, y, width, height]: [i32; 4],
    ) -> Result<(), PdfError> {
        let library = &self.runtime.library;
        let kind = symbol!(
            library,
            FPDF_GetFormType,
            unsafe extern "system" fn(Handle) -> i32
        );
        const ACROFORM: i32 = 1;
        // SAFETY: the document stays live for the whole call.
        if unsafe { kind(self.handle.get()) } != ACROFORM {
            return Ok(());
        }
        let init = symbol!(
            library,
            FPDFDOC_InitFormFillEnvironment,
            unsafe extern "system" fn(Handle, *mut FormInfo) -> Handle
        );
        let exit = symbol!(library, FPDFDOC_ExitFormFillEnvironment, Close);
        let after_load = symbol!(
            library,
            FORM_OnAfterLoadPage,
            unsafe extern "system" fn(Handle, Handle)
        );
        let before_close = symbol!(
            library,
            FORM_OnBeforeClosePage,
            unsafe extern "system" fn(Handle, Handle)
        );
        let draw = symbol!(
            library,
            FPDF_FFLDraw,
            unsafe extern "system" fn(Handle, Handle, Handle, i32, i32, i32, i32, i32, i32)
        );
        let mut info = FormInfo::for_page(page.get(), index as i32);
        // SAFETY: all handles and callback state remain live. The form
        // environment drops before the table and the caller's page are released.
        // Use only page lifecycle and appearance drawing, without action APIs.
        unsafe {
            let form = Resource::new(init(self.handle.get(), &mut info), exit, || {
                "Cannot initialize PDF form appearance".into()
            })?;
            after_load(page.get(), form.get());
            draw(
                form.get(),
                bitmap.get(),
                page.get(),
                x,
                y,
                width,
                height,
                0,
                0,
            );
            before_close(page.get(), form.get());
        }
        Ok(())
    }

    fn load_page(&self, page: u32, cancel: &Cancellation) -> Result<Resource, PdfError> {
        cancel.check()?;
        if page >= self.count {
            return Err(PdfError::InvalidPage);
        }
        let load = symbol!(
            self.runtime.library,
            FPDF_LoadPage,
            unsafe extern "system" fn(Handle, i32) -> Handle
        );
        let close = symbol!(self.runtime.library, FPDF_ClosePage, Close);
        // SAFETY: page fits the valid range of the live document.
        Ok(Resource::new(
            unsafe { load(self.handle.get(), page as i32) },
            close,
            || "Cannot load the selected page".into(),
        )?)
    }

    fn dimensions(&self, page: &Resource) -> Result<PageDimensions, PdfError> {
        let width = symbol!(
            self.runtime.library,
            FPDF_GetPageWidthF,
            unsafe extern "system" fn(Handle) -> f32
        );
        let height = symbol!(
            self.runtime.library,
            FPDF_GetPageHeightF,
            unsafe extern "system" fn(Handle) -> f32
        );
        // SAFETY: both functions read a live page.
        let (w, h) = unsafe { (f64::from(width(page.get())), f64::from(height(page.get()))) };
        if !(w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0) {
            return Err("Unsupported PDF page dimensions".into());
        }
        Ok(PageDimensions {
            width_points: w,
            height_points: h,
        })
    }

    pub fn render_at_width(
        &mut self,
        index: u32,
        width: u32,
        cancel: &Cancellation,
    ) -> Result<Frame, PdfError> {
        if !(1..=raster::MAX_PDFIUM_WIDTH).contains(&width) {
            return Err("Unsupported bitmap width".into());
        }
        let page = self.load_page(index, cancel)?;
        let size = self.dimensions(&page)?;
        let (width, height) = raster::dimensions(width, size.width_points, size.height_points)
            .ok_or("PDF page exceeds output bounds")?;
        self.render_pixels(index, &page, width, height, cancel)
    }

    /// Renders a page at a physical export resolution. Uses a separate
    /// export-only budget (side <= 8000 px, area <= 16 M px) so 150/300 DPI
    /// exports stay within the IPC payload limit while display rendering keeps
    /// its smaller bounds. Pages that cannot fit fail with an explicit error.
    pub fn render_for_export_dpi(
        &mut self,
        index: u32,
        dpi: u32,
        cancel: &Cancellation,
    ) -> Result<Frame, PdfError> {
        if !(72..=600).contains(&dpi) {
            return Err("Unsupported export DPI".into());
        }
        let page = self.load_page(index, cancel)?;
        let size = self.dimensions(&page)?;
        let width = (size.width_points * f64::from(dpi) / 72.0).round();
        let height = (size.height_points * f64::from(dpi) / 72.0).round();
        if !width.is_finite()
            || !height.is_finite()
            || width < 1.0
            || height < 1.0
            || width > f64::from(raster::MAX_EXPORT_SIDE)
            || height > f64::from(raster::MAX_EXPORT_SIDE)
            || width * height > raster::MAX_EXPORT_PIXELS as f64
        {
            return Err(PdfError::Render(
                "Page at this DPI exceeds export limits".into(),
            ));
        }
        self.render_pixels(index, &page, width as u32, height as u32, cancel)
    }

    fn render_pixels(
        &mut self,
        index: u32,
        page: &Resource,
        width: u32,
        height: u32,
        cancel: &Cancellation,
    ) -> Result<Frame, PdfError> {
        let (width, height) = (width as i32, height as i32);
        let create = symbol!(
            self.runtime.library,
            FPDFBitmap_CreateEx,
            unsafe extern "system" fn(i32, i32, i32, *mut u8, i32) -> Handle
        );
        let close = symbol!(self.runtime.library, FPDFBitmap_Destroy, Close);
        let render = symbol!(
            self.runtime.library,
            FPDF_RenderPageBitmap,
            unsafe extern "system" fn(Handle, Handle, i32, i32, i32, i32, i32, i32)
        );
        cancel.check()?;
        let stride = (width * 4) as usize;
        let mut pixels = vec![255; stride * height as usize];
        // SAFETY: bitmap wraps the live allocation and is dropped before rows
        // are rearranged. Dimensions and stride agree with its buffer.
        unsafe {
            let bitmap = Resource::new(
                create(width, height, 4, pixels.as_mut_ptr(), stride as i32),
                close,
                || "Cannot allocate the PDF bitmap".into(),
            )?;
            // Public fpdfview.h reserves widgets for the separate form layer.
            const FPDF_ANNOT: i32 = 0x01;
            render(bitmap.get(), page.get(), 0, 0, width, height, 0, FPDF_ANNOT);
            cancel.check()?;
            self.draw_acroform(page, index, &bitmap, [0, 0, width, height])?;
        }
        cancel.check()?;
        let mid = height as usize / 2 * stride;
        let (top, bottom) = pixels.split_at_mut(mid);
        for (a, b) in top
            .chunks_exact_mut(stride)
            .zip(bottom.rchunks_exact_mut(stride))
        {
            a.swap_with_slice(b);
        }
        Ok(Frame {
            page: index,
            count: self.count,
            width,
            height,
            pixels,
        })
    }

    fn read_metadata(&self, name: &std::ffi::CStr) -> Result<Option<String>, PdfError> {
        let read = symbol!(
            self.runtime.library,
            FPDF_GetMetaText,
            unsafe extern "system" fn(
                Handle,
                *const c_char,
                *mut c_void,
                std::ffi::c_ulong,
            ) -> std::ffi::c_ulong
        );
        // SAFETY: PDFium supports a null buffer to query required bytes.
        let size = unsafe { read(self.handle.get(), name.as_ptr(), std::ptr::null_mut(), 0) };
        if size <= 2 {
            return Ok(None);
        }
        if size > 128 * 1024 || size % 2 != 0 {
            return Err("PDF metadata exceeds supported bounds".into());
        }
        let mut buffer = vec![0u16; size as usize / 2];
        // SAFETY: buffer provides the exact writable size in bytes.
        let used = unsafe {
            read(
                self.handle.get(),
                name.as_ptr(),
                buffer.as_mut_ptr().cast(),
                size,
            )
        };
        if used != size || buffer.last() != Some(&0) {
            return Err("Invalid PDF metadata".into());
        }
        buffer.pop();
        Ok(Some(String::from_utf16_lossy(&buffer)))
    }

    fn ensure_editable(&self) -> Result<(), PdfError> {
        if self.editable {
            Ok(())
        } else {
            Err(PdfError::Access(
                "The document permissions do not allow editing".into(),
            ))
        }
    }

    fn refresh_count(&mut self) -> Result<(), PdfError> {
        let count = symbol!(
            self.runtime.library,
            FPDF_GetPageCount,
            unsafe extern "system" fn(Handle) -> i32
        );
        // SAFETY: the document handle is live for the duration of the call.
        let current = unsafe { count(self.handle.get()) };
        if current <= 0 {
            return Err(PdfError::InvalidDocument(
                "PDF contains no readable pages".into(),
            ));
        }
        self.count = current as u32;
        Ok(())
    }

    fn last_error(&self) -> u32 {
        let address = self.runtime.library.symbol(c"FPDF_GetLastError");
        if address.is_null() {
            return 0;
        }
        // SAFETY: FPDF_GetLastError is `unsigned long FPDF_GetLastError(void)`.
        let error: unsafe extern "system" fn() -> c_ulong =
            unsafe { std::mem::transmute::<*const c_void, _>(address) };
        // SAFETY: reading the thread-local PDFium error code has no inputs.
        unsafe { error() as u32 }
    }

    fn validated_indices(&self, indices: &[u32]) -> Result<Vec<i32>, PdfError> {
        if indices.is_empty() || indices.len() > 100_000 {
            return Err(PdfError::InvalidPage);
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut converted = Vec::with_capacity(indices.len());
        for &index in indices {
            if index >= self.count || !seen.insert(index) {
                return Err(PdfError::InvalidPage);
            }
            let index = i32::try_from(index).map_err(|_| PdfError::InvalidPage)?;
            converted.push(index);
        }
        Ok(converted)
    }
}

impl PdfDocument for NativeDocument {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            metadata: true,
            page_dimensions: true,
            text: true,
            copy: self.copy,
            edit: self.editable,
            annotate: self.annotate,
            print: self.print,
            print_high_quality: self.print_high_quality,
        }
    }

    fn annotate(&self) -> bool {
        self.annotate
    }

    #[allow(clippy::too_many_arguments)]
    fn add_annotation(
        &mut self,
        page: u32,
        kind: AnnotationKind,
        color: AnnotationColor,
        rects: &[crate::text::TextRect],
        contents: Option<&str>,
        stroke: Option<&AnnotationStroke>,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        if !self.annotate {
            return Err(PdfError::Access(
                "The document permissions do not allow annotations".into(),
            ));
        }
        if page >= self.count {
            return Err(PdfError::InvalidPage);
        }
        if rects.len() > 512 || rects.iter().any(|rect| !rect.is_valid()) {
            return Err(PdfError::InvalidPage);
        }
        if !AnnotationStroke::valid_for(kind, stroke) {
            return Err(PdfError::InvalidPage);
        }
        if !kind.is_stroke() && kind != AnnotationKind::Text && rects.is_empty() {
            return Err(PdfError::InvalidPage);
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let subtype = match kind {
            AnnotationKind::Highlight => 9,
            AnnotationKind::Underline => 10,
            AnnotationKind::Strikeout => 12,
            AnnotationKind::Text => 1,
            AnnotationKind::Rectangle => 5,
            AnnotationKind::Circle => 6,
            // PDFium 161 cannot create /Line or /PolyLine annotations. Line
            // and Arrow use a real /Ink annotation with one or three strokes,
            // and /Subj preserves the exact tool after saving and reopening.
            AnnotationKind::Line | AnnotationKind::Arrow | AnnotationKind::Ink => 15,
        };
        let create = symbol!(
            library,
            FPDFPage_CreateAnnot,
            unsafe extern "system" fn(Handle, i32) -> Handle
        );
        let close_annot = symbol!(
            library,
            FPDFPage_CloseAnnot,
            unsafe extern "system" fn(Handle)
        );
        let set_rect = symbol!(
            library,
            FPDFAnnot_SetRect,
            unsafe extern "system" fn(Handle, *const FsRectF) -> i32
        );
        let set_color = symbol!(
            library,
            FPDFAnnot_SetColor,
            unsafe extern "system" fn(Handle, i32, u32, u32, u32, u32) -> i32
        );
        let append_points = symbol!(
            library,
            FPDFAnnot_AppendAttachmentPoints,
            unsafe extern "system" fn(Handle, *const FsQuadPointsF) -> i32
        );
        let set_string = symbol!(
            library,
            FPDFAnnot_SetStringValue,
            unsafe extern "system" fn(Handle, *const c_char, *const u16) -> i32
        );
        let to_page = symbol!(
            library,
            FPDF_DeviceToPage,
            unsafe extern "system" fn(
                Handle,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                *mut f64,
                *mut f64,
            ) -> i32
        );
        const DEVICE: i32 = 1_000_000;
        let map = |nx: f64, ny: f64| -> Result<(f64, f64), PdfError> {
            let dx = (nx.clamp(0.0, 1.0) * f64::from(DEVICE)).round() as i32;
            let dy = (ny.clamp(0.0, 1.0) * f64::from(DEVICE)).round() as i32;
            let (mut px, mut py) = (0.0, 0.0);
            // SAFETY: live page handle and bounded device coordinates.
            let ok = unsafe {
                to_page(
                    handle.get(),
                    0,
                    0,
                    DEVICE,
                    DEVICE,
                    0,
                    dx,
                    dy,
                    &mut px,
                    &mut py,
                )
            };
            if ok == 0 || !px.is_finite() || !py.is_finite() {
                Err(PdfError::Backend(
                    "PDFium could not map annotation coordinates".into(),
                ))
            } else {
                Ok((px, py))
            }
        };
        let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
        let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut quads = Vec::new();
        let mut ink_paths: Vec<Vec<FsPointF>> = Vec::new();
        if let Some(stroke) = stroke.filter(|_| kind.is_stroke()) {
            ink_paths.reserve(stroke.paths.len());
            for path in &stroke.paths {
                let mut mapped = Vec::with_capacity(path.len());
                for &(nx, ny) in path {
                    let (x, y) = map(nx, ny)?;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                    mapped.push(FsPointF {
                        x: x as f32,
                        y: y as f32,
                    });
                }
                ink_paths.push(mapped);
            }
        } else {
            let display_rects: Vec<crate::text::TextRect> =
                if kind == AnnotationKind::Text && rects.is_empty() {
                    vec![crate::text::TextRect {
                        left: 0.04,
                        top: 0.04,
                        right: 0.09,
                        bottom: 0.11,
                    }]
                } else {
                    rects.to_vec()
                };
            quads.reserve(display_rects.len());
            for rect in &display_rects {
                let corners = [
                    map(rect.left, rect.top)?,
                    map(rect.right, rect.top)?,
                    map(rect.left, rect.bottom)?,
                    map(rect.right, rect.bottom)?,
                ];
                for (x, y) in corners {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
                if matches!(
                    kind,
                    AnnotationKind::Highlight
                        | AnnotationKind::Underline
                        | AnnotationKind::Strikeout
                ) {
                    // Canonical PDF QuadPoints order: upper-left, upper-right,
                    // lower-left, lower-right in page user space.
                    let mut sorted = corners;
                    sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let (mut ul, mut ur) = (sorted[0], sorted[1]);
                    if ul.0 > ur.0 {
                        std::mem::swap(&mut ul, &mut ur);
                    }
                    let (mut ll, mut lr) = (sorted[2], sorted[3]);
                    if ll.0 > lr.0 {
                        std::mem::swap(&mut ll, &mut lr);
                    }
                    quads.push(FsQuadPointsF {
                        x1: ul.0 as f32,
                        y1: ul.1 as f32,
                        x2: ur.0 as f32,
                        y2: ur.1 as f32,
                        x3: ll.0 as f32,
                        y3: ll.1 as f32,
                        x4: lr.0 as f32,
                        y4: lr.1 as f32,
                    });
                }
            }
        }
        // Horizontal or vertical strokes have a zero-height or zero-width box;
        // the stroke padding below makes the stored rectangle valid.
        let degenerate = kind.is_stroke();
        if ![min_x, min_y, max_x, max_y].iter().all(|v| v.is_finite())
            || (max_x <= min_x && !degenerate)
            || (max_y <= min_y && !degenerate)
            || max_x < min_x
            || max_y < min_y
        {
            return Err(PdfError::Backend(
                "PDFium produced invalid annotation bounds".into(),
            ));
        }
        // Keep the stroke width inside the annotation rectangle.
        let pad = stroke
            .filter(|_| kind.is_stroke())
            .map_or(0.0, |value| f64::from(value.width) / 2.0 + 1.0);
        let rect = FsRectF {
            left: (min_x - pad) as f32,
            top: (max_y + pad) as f32,
            right: (max_x + pad) as f32,
            bottom: (min_y - pad) as f32,
        };
        // SAFETY: raw is checked by Resource::new, which closes it on drop.
        let annot = Resource::new(
            unsafe { create(handle.get(), subtype) },
            close_annot,
            || "PDFium could not create the annotation".into(),
        )?;
        // SAFETY: annot and handle are live; structs are valid for the calls.
        if unsafe { set_rect(annot.get(), &rect) } == 0 {
            return Err(PdfError::Backend(format!(
                "PDFium could not set the annotation rectangle (error {})",
                self.last_error()
            )));
        }
        // SAFETY: color components are 0..=255; mode 0 is FPDFANNOT_COLORTYPE_Color.
        let color_ok = unsafe {
            set_color(
                annot.get(),
                0,
                u32::from(color.red),
                u32::from(color.green),
                u32::from(color.blue),
                u32::from(color.alpha),
            )
        };
        if color_ok == 0 {
            return Err(PdfError::Backend(
                "PDFium could not set the annotation color".into(),
            ));
        }
        for quad in &quads {
            // SAFETY: annot is live and quad is a complete FS_QUADPOINTSF.
            if unsafe { append_points(annot.get(), quad) } == 0 {
                return Err(PdfError::Backend(
                    "PDFium could not add annotation quad points".into(),
                ));
            }
        }
        if let Some(stroke) = stroke {
            let set_border = symbol!(
                library,
                FPDFAnnot_SetBorder,
                unsafe extern "system" fn(Handle, f32, f32, f32) -> i32
            );
            // SAFETY: annot is live and stroke.width is validated (0.25..=32).
            if unsafe { set_border(annot.get(), 0.0, 0.0, stroke.width) } == 0 {
                return Err(PdfError::Backend(
                    "PDFium could not set the annotation border".into(),
                ));
            }
        }
        if kind.is_stroke() {
            let add_stroke = symbol!(
                library,
                FPDFAnnot_AddInkStroke,
                unsafe extern "system" fn(Handle, *const FsPointF, usize) -> i32
            );
            for path in &ink_paths {
                // SAFETY: annot is live; path is a contiguous FS_POINTF array.
                if unsafe { add_stroke(annot.get(), path.as_ptr(), path.len()) } < 0 {
                    return Err(PdfError::Backend(
                        "PDFium could not add the ink stroke".into(),
                    ));
                }
            }
            let subject = match kind {
                AnnotationKind::Line => c"Line",
                AnnotationKind::Arrow => c"Arrow",
                _ => c"Ink",
            };
            let subject: Vec<u16> = subject
                .to_bytes()
                .iter()
                .map(|byte| u16::from(*byte))
                .chain(std::iter::once(0))
                .collect();
            // /Subj is a standard annotation key and lets the panel recover
            // the exact tool (line, arrow or ink) after reopening the file.
            // SAFETY: key and UTF-16 value are NUL terminated.
            if unsafe { set_string(annot.get(), c"Subj".as_ptr().cast(), subject.as_ptr()) } == 0 {
                return Err(PdfError::Backend(
                    "PDFium could not set the annotation subject".into(),
                ));
            }
        }
        if let Some(text) = contents {
            // Keep stored comments bounded and free of NUL terminators.
            let text: String = text.chars().filter(|ch| *ch != '\0').take(8_192).collect();
            let mut utf16: Vec<u16> = text.encode_utf16().collect();
            utf16.push(0);
            // SAFETY: key is NUL-terminated and utf16 ends with a NUL unit.
            if unsafe { set_string(annot.get(), c"Contents".as_ptr().cast(), utf16.as_ptr()) } == 0
            {
                return Err(PdfError::Backend(
                    "PDFium could not set the annotation contents".into(),
                ));
            }
        }
        let appearance = match kind {
            AnnotationKind::Rectangle => Some(shape_appearance_content(
                5,
                &rect,
                color,
                stroke.map_or(1.0, |value| value.width),
            )),
            AnnotationKind::Circle => Some(shape_appearance_content(
                6,
                &rect,
                color,
                stroke.map_or(1.0, |value| value.width),
            )),
            AnnotationKind::Line | AnnotationKind::Arrow | AnnotationKind::Ink => {
                let width = stroke.map_or(1.0, |value| value.width);
                Some(ink_appearance_content(&ink_paths, color, width))
            }
            _ => None,
        };
        if let Some(content) = appearance
            && !content.is_empty()
        {
            set_appearance_stream(annot.get(), library, &content)?;
        }
        cancel.check()?;
        Ok(())
    }

    fn list_annotations(&mut self, cancel: &Cancellation) -> Result<Vec<AnnotationInfo>, PdfError> {
        cancel.check()?;
        let library = &self.runtime.library;
        let count_symbol = symbol!(
            library,
            FPDFPage_GetAnnotCount,
            unsafe extern "system" fn(Handle) -> i32
        );
        let get_symbol = symbol!(
            library,
            FPDFPage_GetAnnot,
            unsafe extern "system" fn(Handle, i32) -> Handle
        );
        let close_annot = symbol!(
            library,
            FPDFPage_CloseAnnot,
            unsafe extern "system" fn(Handle)
        );
        let subtype = symbol!(
            library,
            FPDFAnnot_GetSubtype,
            unsafe extern "system" fn(Handle) -> i32
        );
        let get_color = symbol!(
            library,
            FPDFAnnot_GetColor,
            unsafe extern "system" fn(Handle, i32, *mut u32, *mut u32, *mut u32, *mut u32) -> i32
        );
        let get_rect = symbol!(
            library,
            FPDFAnnot_GetRect,
            unsafe extern "system" fn(Handle, *mut FsRectF) -> i32
        );
        let get_border = symbol!(
            library,
            FPDFAnnot_GetBorder,
            unsafe extern "system" fn(Handle, *mut f32, *mut f32, *mut f32) -> i32
        );
        let get_string = symbol!(
            library,
            FPDFAnnot_GetStringValue,
            unsafe extern "system" fn(Handle, *const c_char, *mut u16, c_ulong) -> c_ulong
        );
        let to_device = symbol!(
            library,
            FPDF_PageToDevice,
            unsafe extern "system" fn(
                Handle,
                i32,
                i32,
                i32,
                i32,
                i32,
                f64,
                f64,
                *mut i32,
                *mut i32,
            ) -> i32
        );
        let mut result = Vec::new();
        for page_index in 0..self.count {
            cancel.check()?;
            let page = self.load_page(page_index, cancel)?;
            // SAFETY: live page handle.
            let raw_count = unsafe { count_symbol(page.get()) };
            if raw_count <= 0 {
                continue;
            }
            let raw_count = raw_count.min(512) as u32;
            for index in 0..raw_count {
                if result.len() >= 5_000 {
                    return Err(PdfError::Backend(
                        "The document has too many annotations to list".into(),
                    ));
                }
                // SAFETY: index is within the reported count.
                let handle = unsafe { get_symbol(page.get(), index as i32) };
                if handle.is_null() {
                    continue;
                }
                // SAFETY: handle is closed by Resource on drop.
                let annot = Resource::new(handle, close_annot, || "Invalid annotation".into())?;
                // SAFETY: annot is live.
                let raw_subtype = unsafe { subtype(annot.get()) };
                let kind = match raw_subtype {
                    1 => AnnotationKind::Text,
                    5 => AnnotationKind::Rectangle,
                    6 => AnnotationKind::Circle,
                    9 => AnnotationKind::Highlight,
                    10 => AnnotationKind::Underline,
                    12 => AnnotationKind::Strikeout,
                    15 => AnnotationKind::Ink,
                    _ => continue,
                };
                let (mut r, mut g, mut b, mut a) = (0u32, 0u32, 0u32, 255u32);
                // SAFETY: out pointers are valid; color mode 0 is Color.
                let has_color =
                    unsafe { get_color(annot.get(), 0, &mut r, &mut g, &mut b, &mut a) };
                let color = if has_color != 0 {
                    AnnotationColor {
                        red: r.min(255) as u8,
                        green: g.min(255) as u8,
                        blue: b.min(255) as u8,
                        alpha: a.min(255) as u8,
                    }
                } else {
                    // FPDFAnnot_GetColor fails when the annotation has an
                    // appearance stream (external editors and PDFium after a
                    // render). Read the color from the appearance content as
                    // a fallback.
                    appearance_color(annot.get(), library).unwrap_or(AnnotationColor::YELLOW)
                };
                let mut rect = FsRectF {
                    left: 0.0,
                    top: 0.0,
                    right: 0.0,
                    bottom: 0.0,
                };
                // SAFETY: rect is a valid FS_RECTF output.
                if unsafe { get_rect(annot.get(), &mut rect) } == 0 {
                    continue;
                }
                let (mut left, mut top, mut right, mut bottom) = (
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                );
                const DEVICE: i32 = OBJECT_DEVICE;
                for (px, py) in [
                    (f64::from(rect.left), f64::from(rect.top)),
                    (f64::from(rect.right), f64::from(rect.top)),
                    (f64::from(rect.left), f64::from(rect.bottom)),
                    (f64::from(rect.right), f64::from(rect.bottom)),
                ] {
                    let (mut dx, mut dy) = (0i32, 0i32);
                    // SAFETY: live page and bounded device size.
                    let ok = unsafe {
                        to_device(
                            page.get(),
                            0,
                            0,
                            DEVICE,
                            DEVICE,
                            0,
                            px,
                            py,
                            &mut dx,
                            &mut dy,
                        )
                    };
                    if ok != 0 {
                        let nx = f64::from(dx) / f64::from(DEVICE);
                        let ny = f64::from(dy) / f64::from(DEVICE);
                        left = left.min(nx);
                        top = top.min(ny);
                        right = right.max(nx);
                        bottom = bottom.max(ny);
                    }
                }
                let rect = if [left, top, right, bottom].iter().all(|v| v.is_finite())
                    && right > left
                    && bottom > top
                {
                    crate::text::TextRect {
                        left: left.clamp(0.0, 1.0),
                        top: top.clamp(0.0, 1.0),
                        right: right.clamp(0.0, 1.0),
                        bottom: bottom.clamp(0.0, 1.0),
                    }
                } else {
                    crate::text::TextRect {
                        left: 0.0,
                        top: 0.0,
                        right: 0.01,
                        bottom: 0.01,
                    }
                };
                // SAFETY: first call with null buffer returns required byte length.
                let required =
                    unsafe { get_string(annot.get(), c"Contents".as_ptr().cast(), null_mut(), 0) };
                let contents = if required == 0 || required > 64 * 1024 {
                    String::new()
                } else {
                    let units = (required as usize).div_ceil(2) + 1;
                    let mut buffer = vec![0u16; units];
                    // SAFETY: buffer has units*2 bytes, matching required bytes.
                    let written = unsafe {
                        get_string(
                            annot.get(),
                            c"Contents".as_ptr().cast(),
                            buffer.as_mut_ptr(),
                            (buffer.len() * 2) as c_ulong,
                        )
                    };
                    let take = (written as usize / 2).min(buffer.len());
                    let end = buffer[..take].iter().position(|u| *u == 0).unwrap_or(take);
                    String::from_utf16_lossy(&buffer[..end])
                };
                let kind = if raw_subtype == 15 {
                    let required =
                        unsafe { get_string(annot.get(), c"Subj".as_ptr().cast(), null_mut(), 0) };
                    if required == 0 || required > 256 {
                        kind
                    } else {
                        let units = (required as usize).div_ceil(2) + 1;
                        let mut buffer = vec![0u16; units];
                        // SAFETY: buffer has units*2 bytes, matching required bytes.
                        let written = unsafe {
                            get_string(
                                annot.get(),
                                c"Subj".as_ptr().cast(),
                                buffer.as_mut_ptr(),
                                (buffer.len() * 2) as c_ulong,
                            )
                        };
                        let take = (written as usize / 2).min(buffer.len());
                        let end = buffer[..take].iter().position(|u| *u == 0).unwrap_or(take);
                        match String::from_utf16_lossy(&buffer[..end]).as_str() {
                            "Line" => AnnotationKind::Line,
                            "Arrow" => AnnotationKind::Arrow,
                            _ => AnnotationKind::Ink,
                        }
                    }
                } else {
                    kind
                };
                let (mut h_radius, mut v_radius, mut border_width) = (0.0f32, 0.0f32, 0.0f32);
                // SAFETY: out pointers are valid; PDFium writes the border values.
                let width = if unsafe {
                    get_border(annot.get(), &mut h_radius, &mut v_radius, &mut border_width)
                } != 0
                    && border_width.is_finite()
                    && (crate::engine::MIN_STROKE_WIDTH..=crate::engine::MAX_STROKE_WIDTH)
                        .contains(&border_width)
                {
                    Some(border_width)
                } else {
                    None
                };
                result.push(AnnotationInfo {
                    page: page_index,
                    index,
                    kind,
                    color,
                    rect,
                    contents,
                    width,
                });
            }
        }
        cancel.check()?;
        Ok(result)
    }

    fn update_annotation(
        &mut self,
        page: u32,
        index: u32,
        color: Option<AnnotationColor>,
        contents: Option<&str>,
        width: Option<f32>,
        bounds: Option<crate::text::TextRect>,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        if !self.annotate {
            return Err(PdfError::Access(
                "The document permissions do not allow annotations".into(),
            ));
        }
        if page >= self.count
            || bounds.is_some_and(|bounds| {
                !bounds.is_valid() || color.is_some() || contents.is_some() || width.is_some()
            })
        {
            return Err(PdfError::InvalidPage);
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let get_symbol = symbol!(
            library,
            FPDFPage_GetAnnot,
            unsafe extern "system" fn(Handle, i32) -> Handle
        );
        let close_annot = symbol!(
            library,
            FPDFPage_CloseAnnot,
            unsafe extern "system" fn(Handle)
        );
        let set_color = symbol!(
            library,
            FPDFAnnot_SetColor,
            unsafe extern "system" fn(Handle, i32, u32, u32, u32, u32) -> i32
        );
        let set_string = symbol!(
            library,
            FPDFAnnot_SetStringValue,
            unsafe extern "system" fn(Handle, *const c_char, *const u16) -> i32
        );
        // SAFETY: index bounds are checked by PDFium returning null.
        let raw = unsafe { get_symbol(handle.get(), index as i32) };
        if raw.is_null() {
            return Err(PdfError::InvalidPage);
        }
        let annot = Resource::new(raw, close_annot, || "Invalid annotation".into())?;
        if let Some(color) = color {
            // SAFETY: annot is live and color is bounded.
            let mut ok = unsafe {
                set_color(
                    annot.get(),
                    0,
                    u32::from(color.red),
                    u32::from(color.green),
                    u32::from(color.blue),
                    u32::from(color.alpha),
                )
            };
            if ok == 0 {
                // FPDFAnnot_SetColor fails when the annotation already has an
                // appearance stream. Clear /AP so PDFium regenerates it from
                // /C, /Border and the geometry on render and save.
                let clear_ap = symbol!(
                    library,
                    FPDFAnnot_SetAP,
                    unsafe extern "system" fn(Handle, i32, *const u16) -> i32
                );
                // SAFETY: annot is live; null clears every appearance mode.
                let cleared = unsafe { clear_ap(annot.get(), 0, std::ptr::null()) };
                if cleared != 0 {
                    // SAFETY: annot is live and color is bounded.
                    ok = unsafe {
                        set_color(
                            annot.get(),
                            0,
                            u32::from(color.red),
                            u32::from(color.green),
                            u32::from(color.blue),
                            u32::from(color.alpha),
                        )
                    };
                }
            }
            if ok == 0 {
                return Err(PdfError::Backend(
                    "PDFium could not update the annotation color".into(),
                ));
            }
        }
        if let Some(text) = contents {
            let text: String = text.chars().filter(|ch| *ch != '\0').take(8_192).collect();
            let mut utf16: Vec<u16> = text.encode_utf16().collect();
            utf16.push(0);
            // SAFETY: annot is live and utf16 is NUL terminated.
            if unsafe { set_string(annot.get(), c"Contents".as_ptr().cast(), utf16.as_ptr()) } == 0
            {
                return Err(PdfError::Backend(
                    "PDFium could not update the annotation contents".into(),
                ));
            }
        }
        if color.is_some() {
            rebuild_appearance(annot.get(), library)?;
        }
        cancel.check()?;
        if let Some(bounds) = bounds {
            let subtype = symbol!(
                library,
                FPDFAnnot_GetSubtype,
                unsafe extern "system" fn(Handle) -> i32
            );
            let (x0, y0) = display_to_page(handle.get(), library, bounds.left, bounds.top)?;
            let (x1, y1) = display_to_page(handle.get(), library, bounds.right, bounds.bottom)?;
            let target = FsRectF {
                left: x0.min(x1) as f32,
                right: x0.max(x1) as f32,
                bottom: y0.min(y1) as f32,
                top: y0.max(y1) as f32,
            };
            // SAFETY: the annotation is live and geometry was mapped by PDFium.
            match unsafe { subtype(annot.get()) } {
                5 | 6 => {
                    let set_rect = symbol!(
                        library,
                        FPDFAnnot_SetRect,
                        unsafe extern "system" fn(Handle, *const FsRectF) -> i32
                    );
                    let get_rect = symbol!(
                        library,
                        FPDFAnnot_GetRect,
                        unsafe extern "system" fn(Handle, *mut FsRectF) -> i32
                    );
                    let mut previous = FsRectF {
                        left: 0.0,
                        top: 0.0,
                        right: 0.0,
                        bottom: 0.0,
                    };
                    if unsafe { get_rect(annot.get(), &mut previous) } == 0
                        || unsafe { set_rect(annot.get(), &target) } == 0
                    {
                        return Err(PdfError::InvalidPage);
                    }
                    let result = rebuild_appearance(annot.get(), library);
                    if result.is_err() {
                        // SAFETY: restore the rectangle read from the same live annotation.
                        unsafe {
                            set_rect(annot.get(), &previous);
                        }
                        let _ = rebuild_appearance(annot.get(), library);
                    }
                    return result;
                }
                15 => {
                    let get_border = symbol!(
                        library,
                        FPDFAnnot_GetBorder,
                        unsafe extern "system" fn(Handle, *mut f32, *mut f32, *mut f32) -> i32
                    );
                    let (mut horizontal, mut vertical, mut stroke) = (0.0, 0.0, 1.0);
                    unsafe {
                        get_border(annot.get(), &mut horizontal, &mut vertical, &mut stroke);
                    }
                    return set_annotation_border_width(
                        handle.get(),
                        index,
                        annot,
                        where_width(stroke),
                        Some(target),
                        library,
                    );
                }
                _ => return Err(PdfError::Unsupported),
            }
        }
        if let Some(width) = width {
            if !width.is_finite()
                || !(crate::engine::MIN_STROKE_WIDTH..=crate::engine::MAX_STROKE_WIDTH)
                    .contains(&width)
            {
                return Err(PdfError::InvalidPage);
            }
            set_annotation_border_width(handle.get(), index, annot, width, None, library)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_text_with_font(
        &mut self,
        page: u32,
        text: &str,
        x: f64,
        y: f64,
        size: f32,
        font: crate::engine::TextFont,
        color: AnnotationColor,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        if !self.editable {
            return Err(PdfError::Access(
                "The document permissions do not allow content editing".into(),
            ));
        }
        if page >= self.count {
            return Err(PdfError::InvalidPage);
        }
        let clean: String = text
            .chars()
            .filter(|ch| *ch != '\0' && *ch != '\r' && *ch != '\n')
            .take(512)
            .collect();
        if clean.trim().is_empty()
            || !x.is_finite()
            || !y.is_finite()
            || !(0.0..=1.0).contains(&x)
            || !(0.0..=1.0).contains(&y)
            || !size.is_finite()
            || !(4.0..=144.0).contains(&size)
        {
            return Err(PdfError::InvalidPage);
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let new_text = symbol!(
            library,
            FPDFPageObj_NewTextObj,
            unsafe extern "system" fn(Handle, *const c_char, f32) -> Handle
        );
        let set_text = symbol!(
            library,
            FPDFText_SetText,
            unsafe extern "system" fn(Handle, *const u16) -> i32
        );
        let set_color = symbol!(
            library,
            FPDFPageObj_SetFillColor,
            unsafe extern "system" fn(Handle, u32, u32, u32, u32) -> i32
        );
        let set_matrix = symbol!(
            library,
            FPDFPageObj_SetMatrix,
            unsafe extern "system" fn(Handle, *const FsMatrix) -> i32
        );
        let insert = symbol!(
            library,
            FPDFPage_InsertObject,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let generate = symbol!(
            library,
            FPDFPage_GenerateContent,
            unsafe extern "system" fn(Handle) -> i32
        );
        let destroy = symbol!(library, FPDFPageObj_Destroy, Close);
        let to_page = symbol!(
            library,
            FPDF_DeviceToPage,
            unsafe extern "system" fn(
                Handle,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                *mut f64,
                *mut f64,
            ) -> i32
        );
        const DEVICE: i32 = 1_000_000;
        let map = |nx: f64, ny: f64| -> Result<(f64, f64), PdfError> {
            let dx = (nx.clamp(0.0, 1.0) * f64::from(DEVICE)).round() as i32;
            let dy = (ny.clamp(0.0, 1.0) * f64::from(DEVICE)).round() as i32;
            let (mut px, mut py) = (0.0, 0.0);
            // SAFETY: live page handle and bounded device coordinates.
            let ok = unsafe {
                to_page(
                    handle.get(),
                    0,
                    0,
                    DEVICE,
                    DEVICE,
                    0,
                    dx,
                    dy,
                    &mut px,
                    &mut py,
                )
            };
            if ok == 0 || !px.is_finite() || !py.is_finite() {
                Err(PdfError::Backend(
                    "PDFium could not map text coordinates".into(),
                ))
            } else {
                Ok((px, py))
            }
        };
        let (ox, oy) = map(0.0, 0.0)?;
        let (rx, ry) = map(1.0, 0.0)?;
        let (bx, by) = map(0.0, 1.0)?;
        let width = (rx - ox).hypot(ry - oy);
        let height = (bx - ox).hypot(by - oy);
        let (tx, ty) = map(x, y)?;
        if width <= 0.0 || height <= 0.0 {
            return Err(PdfError::Backend(
                "PDFium produced an invalid display size".into(),
            ));
        }
        // Display x axis and display up axis expressed in page user space.
        let matrix = FsMatrix {
            a: ((rx - ox) / width) as f32,
            b: ((ry - oy) / width) as f32,
            c: (-(bx - ox) / height) as f32,
            d: (-(by - oy) / height) as f32,
            e: tx as f32,
            f: ty as f32,
        };
        // SAFETY: document handle is live; font name is NUL terminated.
        let raw = unsafe { new_text(self.handle.get(), font.name().as_ptr(), size) };
        if raw.is_null() {
            return Err(PdfError::Backend(
                "PDFium could not create the text object".into(),
            ));
        }
        let prepared = (|| -> Result<(), PdfError> {
            let mut utf16: Vec<u16> = clean.encode_utf16().collect();
            utf16.push(0);
            // SAFETY: raw is live and utf16 is NUL terminated.
            if unsafe { set_text(raw, utf16.as_ptr()) } == 0 {
                return Err(PdfError::Backend(
                    "PDFium could not set the inserted text".into(),
                ));
            }
            // SAFETY: raw is live; components are 0..=255 and text is opaque.
            if unsafe {
                set_color(
                    raw,
                    u32::from(color.red),
                    u32::from(color.green),
                    u32::from(color.blue),
                    255,
                )
            } == 0
            {
                return Err(PdfError::Backend(
                    "PDFium could not set the text color".into(),
                ));
            }
            // SAFETY: raw is live and matrix is a complete FS_MATRIX.
            if unsafe { set_matrix(raw, &matrix) } == 0 {
                return Err(PdfError::Backend(
                    "PDFium could not place the text object".into(),
                ));
            }
            Ok(())
        })();
        if let Err(error) = prepared {
            // SAFETY: raw is owned until FPDFPage_InsertObject takes it.
            unsafe { destroy(raw) };
            return Err(error);
        }
        // FPDFPage_InsertObject takes ownership and frees the object on failure.
        // SAFETY: page and raw are live; raw is not used after this call.
        if unsafe { insert(handle.get(), raw) } == 0 {
            return Err(PdfError::Backend(
                "PDFium could not insert the text object".into(),
            ));
        }
        // SAFETY: page is live and owns the inserted object.
        if unsafe { generate(handle.get()) } == 0 {
            return Err(PdfError::Backend(
                "PDFium could not regenerate the page content".into(),
            ));
        }
        self.bump_generation();
        cancel.check()?;
        Ok(())
    }

    fn add_text_overlays(
        &mut self,
        page: u32,
        overlays: &[TextOverlay],
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        if !self.editable {
            return Err(PdfError::Access(
                "The document permissions do not allow content editing".into(),
            ));
        }
        if page >= self.count || overlays.is_empty() || overlays.len() > 32 {
            return Err(PdfError::InvalidPage);
        }
        if !overlays.iter().all(TextOverlay::validate) {
            return Err(PdfError::InvalidPage);
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let new_text = symbol!(
            library,
            FPDFPageObj_NewTextObj,
            unsafe extern "system" fn(Handle, *const c_char, f32) -> Handle
        );
        let set_text = symbol!(
            library,
            FPDFText_SetText,
            unsafe extern "system" fn(Handle, *const u16) -> i32
        );
        let set_color = symbol!(
            library,
            FPDFPageObj_SetFillColor,
            unsafe extern "system" fn(Handle, u32, u32, u32, u32) -> i32
        );
        let set_matrix = symbol!(
            library,
            FPDFPageObj_SetMatrix,
            unsafe extern "system" fn(Handle, *const FsMatrix) -> i32
        );
        let insert = symbol!(
            library,
            FPDFPage_InsertObject,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let generate = symbol!(
            library,
            FPDFPage_GenerateContent,
            unsafe extern "system" fn(Handle) -> i32
        );
        let destroy = symbol!(library, FPDFPageObj_Destroy, Close);
        let to_page = symbol!(
            library,
            FPDF_DeviceToPage,
            unsafe extern "system" fn(
                Handle,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                *mut f64,
                *mut f64,
            ) -> i32
        );
        const DEVICE: i32 = 1_000_000;
        let map = |nx: f64, ny: f64| -> Result<(f64, f64), PdfError> {
            let dx = (nx.clamp(0.0, 1.0) * f64::from(DEVICE)).round() as i32;
            let dy = (ny.clamp(0.0, 1.0) * f64::from(DEVICE)).round() as i32;
            let (mut px, mut py) = (0.0, 0.0);
            // SAFETY: live page handle and bounded device coordinates.
            let ok = unsafe {
                to_page(
                    handle.get(),
                    0,
                    0,
                    DEVICE,
                    DEVICE,
                    0,
                    dx,
                    dy,
                    &mut px,
                    &mut py,
                )
            };
            if ok == 0 || !px.is_finite() || !py.is_finite() {
                Err(PdfError::Backend(
                    "PDFium could not map overlay coordinates".into(),
                ))
            } else {
                Ok((px, py))
            }
        };
        let (ox, oy) = map(0.0, 0.0)?;
        let (rx, ry) = map(1.0, 0.0)?;
        let (bx, by) = map(0.0, 1.0)?;
        let display_width = (rx - ox).hypot(ry - oy);
        let display_height = (bx - ox).hypot(by - oy);
        if display_width <= 0.0 || display_height <= 0.0 {
            return Err(PdfError::Backend(
                "PDFium produced an invalid display size".into(),
            ));
        }
        let (ux, uy) = ((rx - ox) / display_width, (ry - oy) / display_width);
        let (vx, vy) = ((bx - ox) / display_height, (by - oy) / display_height);
        for overlay in overlays {
            cancel.check()?;
            let clean: String = overlay
                .text
                .chars()
                .filter(|ch| *ch != '\0' && *ch != '\r' && *ch != '\n')
                .collect();
            let (mut tx, mut ty) = map(overlay.x, overlay.y)?;
            let angle = f64::from(overlay.rotation).to_radians();
            let (sin, cos) = angle.sin_cos();
            let (u2x, u2y) = (ux * cos + vx * sin, uy * cos + vy * sin);
            let (v2x, v2y) = (-ux * sin + vx * cos, -uy * sin + vy * cos);
            let units = match overlay.font {
                TextFont::Helvetica => 0.52,
                TextFont::HelveticaBold => 0.56,
                TextFont::HelveticaOblique => 0.52,
                TextFont::Times | TextFont::TimesBold | TextFont::TimesItalic => 0.48,
                TextFont::Courier | TextFont::CourierBold | TextFont::CourierOblique => 0.60,
            };
            let width_points = clean.chars().count() as f64 * f64::from(overlay.size) * units;
            let shift = match overlay.align {
                TextAlign::Left => 0.0,
                TextAlign::Center => -width_points / 2.0,
                TextAlign::Right => -width_points,
            };
            tx += u2x * shift;
            ty += u2y * shift;
            let matrix = FsMatrix {
                a: u2x as f32,
                b: u2y as f32,
                c: (-v2x) as f32,
                d: (-v2y) as f32,
                e: tx as f32,
                f: ty as f32,
            };
            // SAFETY: document handle is live; font name is NUL terminated.
            let raw = unsafe {
                new_text(
                    self.handle.get(),
                    overlay.font.name().as_ptr(),
                    overlay.size,
                )
            };
            if raw.is_null() {
                return Err(PdfError::Backend(
                    "PDFium could not create the overlay text object".into(),
                ));
            }
            let prepared = (|| -> Result<(), PdfError> {
                let mut utf16: Vec<u16> = clean.encode_utf16().collect();
                utf16.push(0);
                // SAFETY: raw is live and utf16 is NUL terminated.
                if unsafe { set_text(raw, utf16.as_ptr()) } == 0 {
                    return Err(PdfError::Backend(
                        "PDFium could not set the overlay text".into(),
                    ));
                }
                // PDFium 161 loses old ExtGState resources when content is
                // regenerated with a translucent fill (the stream keeps a
                // dangling /FXEn gs reference). Compose the requested opacity
                // over white paper and emit an opaque fill so saved PDFs stay
                // valid for every reader. On white pages this matches the
                // visual opacity; over images it is not transparent.
                let blend = |component: u8| -> u32 {
                    let alpha = u32::from(overlay.color.alpha);
                    let value = u32::from(component);
                    (value * alpha + 255 * (255 - alpha) + 127) / 255
                };
                // SAFETY: raw is live; components are 0..=255 and the fill is opaque.
                if unsafe {
                    set_color(
                        raw,
                        blend(overlay.color.red),
                        blend(overlay.color.green),
                        blend(overlay.color.blue),
                        255,
                    )
                } == 0
                {
                    return Err(PdfError::Backend(
                        "PDFium could not set the overlay color".into(),
                    ));
                }
                // SAFETY: raw is live and matrix is a complete FS_MATRIX.
                if unsafe { set_matrix(raw, &matrix) } == 0 {
                    return Err(PdfError::Backend(
                        "PDFium could not place the overlay text object".into(),
                    ));
                }
                Ok(())
            })();
            if let Err(error) = prepared {
                // SAFETY: raw is owned until FPDFPage_InsertObject takes it.
                unsafe { destroy(raw) };
                return Err(error);
            }
            // FPDFPage_InsertObject takes ownership and frees the object on failure.
            // SAFETY: page and raw are live; raw is not used after this call.
            if unsafe { insert(handle.get(), raw) } == 0 {
                return Err(PdfError::Backend(
                    "PDFium could not insert the overlay text object".into(),
                ));
            }
        }
        // SAFETY: page is live and owns every inserted object.
        if unsafe { generate(handle.get()) } == 0 {
            return Err(PdfError::Backend(
                "PDFium could not regenerate the page content".into(),
            ));
        }
        self.bump_generation();
        cancel.check()?;
        Ok(())
    }

    fn list_form_fields(
        &mut self,
        page: u32,
        cancel: &Cancellation,
    ) -> Result<Vec<FormField>, PdfError> {
        cancel.check()?;
        let library = &self.runtime.library;
        let kind = symbol!(
            library,
            FPDF_GetFormType,
            unsafe extern "system" fn(Handle) -> i32
        );
        // SAFETY: document handle is live.
        if unsafe { kind(self.handle.get()) } != 1 {
            return Ok(Vec::new());
        }
        let page_res = self.load_page(page, cancel)?;
        let init = symbol!(
            library,
            FPDFDOC_InitFormFillEnvironment,
            unsafe extern "system" fn(Handle, *mut FormInfo) -> Handle
        );
        let exit = symbol!(library, FPDFDOC_ExitFormFillEnvironment, Close);
        let after_load = symbol!(
            library,
            FORM_OnAfterLoadPage,
            unsafe extern "system" fn(Handle, Handle)
        );
        let before_close = symbol!(
            library,
            FORM_OnBeforeClosePage,
            unsafe extern "system" fn(Handle, Handle)
        );
        let annot_count = symbol!(
            library,
            FPDFPage_GetAnnotCount,
            unsafe extern "system" fn(Handle) -> i32
        );
        let get_annot = symbol!(
            library,
            FPDFPage_GetAnnot,
            unsafe extern "system" fn(Handle, i32) -> Handle
        );
        let close_annot = symbol!(
            library,
            FPDFPage_CloseAnnot,
            unsafe extern "system" fn(Handle)
        );
        let subtype = symbol!(
            library,
            FPDFAnnot_GetSubtype,
            unsafe extern "system" fn(Handle) -> i32
        );
        let field_type = symbol!(
            library,
            FPDFAnnot_GetFormFieldType,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let field_name = symbol!(
            library,
            FPDFAnnot_GetFormFieldName,
            unsafe extern "system" fn(Handle, Handle, *mut u16, c_ulong) -> c_ulong
        );
        let field_value = symbol!(
            library,
            FPDFAnnot_GetFormFieldValue,
            unsafe extern "system" fn(Handle, Handle, *mut u16, c_ulong) -> c_ulong
        );
        let field_flags = symbol!(
            library,
            FPDFAnnot_GetFormFieldFlags,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let is_checked = symbol!(
            library,
            FPDFAnnot_IsChecked,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let get_rect = symbol!(
            library,
            FPDFAnnot_GetRect,
            unsafe extern "system" fn(Handle, *mut FsRectF) -> i32
        );
        let option_count = symbol!(
            library,
            FPDFAnnot_GetOptionCount,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let option_label = symbol!(
            library,
            FPDFAnnot_GetOptionLabel,
            unsafe extern "system" fn(Handle, Handle, i32, *mut u16, c_ulong) -> c_ulong
        );
        let option_selected = symbol!(
            library,
            FPDFAnnot_IsOptionSelected,
            unsafe extern "system" fn(Handle, Handle, i32) -> i32
        );
        let mut fields = Vec::new();
        let mut info = FormInfo::for_page(page_res.get(), page as i32);
        // SAFETY: the form environment, page and annotation handles stay live
        // during the loop; each annotation is closed before the next one.
        unsafe {
            let form = Resource::new(init(self.handle.get(), &mut info), exit, || {
                "Cannot initialize PDFium form fields".into()
            })?;
            after_load(page_res.get(), form.get());
            let count = annot_count(page_res.get()).clamp(0, 4096);
            for index in 0..count {
                cancel.check()?;
                let annot = get_annot(page_res.get(), index);
                if annot.is_null() {
                    continue;
                }
                if subtype(annot) == 20 {
                    let raw_type = field_type(form.get(), annot);
                    let kind = match raw_type {
                        6 => FormFieldKind::Text,
                        2 => FormFieldKind::Checkbox,
                        3 => FormFieldKind::Radio,
                        4 => FormFieldKind::Combo,
                        5 => FormFieldKind::List,
                        _ => FormFieldKind::Other,
                    };
                    let mut rect = FsRectF {
                        left: 0.0,
                        top: 0.0,
                        right: 0.0,
                        bottom: 0.0,
                    };
                    if get_rect(annot, &mut rect) != 0 && (kind != FormFieldKind::Other) {
                        let mut left = 1.0f64;
                        let mut top = 1.0f64;
                        let mut right = 0.0f64;
                        let mut bottom = 0.0f64;
                        for (x, y) in [
                            (f64::from(rect.left), f64::from(rect.bottom)),
                            (f64::from(rect.left), f64::from(rect.top)),
                            (f64::from(rect.right), f64::from(rect.bottom)),
                            (f64::from(rect.right), f64::from(rect.top)),
                        ] {
                            let (nx, ny) = page_to_display(page_res.get(), library, x, y)?;
                            left = left.min(nx);
                            top = top.min(ny);
                            right = right.max(nx);
                            bottom = bottom.max(ny);
                        }
                        let left = left.clamp(0.0, 1.0);
                        let right = right.clamp(0.0, 1.0);
                        let top = top.clamp(0.0, 1.0);
                        let bottom = bottom.clamp(0.0, 1.0);
                        let mut options = Vec::new();
                        let mut selected_options = Vec::new();
                        if matches!(kind, FormFieldKind::Combo | FormFieldKind::List) {
                            let option_total = option_count(form.get(), annot).clamp(0, 256);
                            for option in 0..option_total {
                                if let Some(label) =
                                    form_option_string(option_label, form.get(), annot, option)
                                {
                                    if option_selected(form.get(), annot, option) != 0 {
                                        selected_options.push(option as u32);
                                    }
                                    options.push(label);
                                }
                            }
                        }
                        fields.push(FormField {
                            index: index as u32,
                            kind,
                            name: form_string(field_name, form.get(), annot).unwrap_or_default(),
                            value: form_string(field_value, form.get(), annot).unwrap_or_default(),
                            checked: is_checked(form.get(), annot) != 0,
                            read_only: field_flags(form.get(), annot) & 1 != 0,
                            options,
                            selected_options,
                            rect: TextRect {
                                left: left.min(right),
                                top: top.min(bottom),
                                right: left.max(right),
                                bottom: top.max(bottom),
                            },
                        });
                    }
                }
                close_annot(annot);
            }
            before_close(page_res.get(), form.get());
        }
        Ok(fields)
    }

    fn set_form_text(
        &mut self,
        page: u32,
        field: u32,
        text: &str,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        if text.chars().count() > 1024 || field > 4095 {
            return Err(PdfError::InvalidPage);
        }
        let library = &self.runtime.library;
        let page_res = self.load_page(page, cancel)?;
        let init = symbol!(
            library,
            FPDFDOC_InitFormFillEnvironment,
            unsafe extern "system" fn(Handle, *mut FormInfo) -> Handle
        );
        let exit = symbol!(library, FPDFDOC_ExitFormFillEnvironment, Close);
        let after_load = symbol!(
            library,
            FORM_OnAfterLoadPage,
            unsafe extern "system" fn(Handle, Handle)
        );
        let before_close = symbol!(
            library,
            FORM_OnBeforeClosePage,
            unsafe extern "system" fn(Handle, Handle)
        );
        let get_annot = symbol!(
            library,
            FPDFPage_GetAnnot,
            unsafe extern "system" fn(Handle, i32) -> Handle
        );
        let close_annot = symbol!(
            library,
            FPDFPage_CloseAnnot,
            unsafe extern "system" fn(Handle)
        );
        let subtype = symbol!(
            library,
            FPDFAnnot_GetSubtype,
            unsafe extern "system" fn(Handle) -> i32
        );
        let field_type = symbol!(
            library,
            FPDFAnnot_GetFormFieldType,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let field_flags = symbol!(
            library,
            FPDFAnnot_GetFormFieldFlags,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let get_rect = symbol!(
            library,
            FPDFAnnot_GetRect,
            unsafe extern "system" fn(Handle, *mut FsRectF) -> i32
        );
        let down = symbol!(
            library,
            FORM_OnLButtonDown,
            unsafe extern "system" fn(Handle, Handle, i32, f64, f64) -> i32
        );
        let up = symbol!(
            library,
            FORM_OnLButtonUp,
            unsafe extern "system" fn(Handle, Handle, i32, f64, f64) -> i32
        );
        let select_all = symbol!(
            library,
            FORM_SelectAllText,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let on_char = symbol!(
            library,
            FORM_OnChar,
            unsafe extern "system" fn(Handle, Handle, u16, i32) -> i32
        );
        let kill_focus = symbol!(
            library,
            FORM_ForceToKillFocus,
            unsafe extern "system" fn(Handle)
        );
        let generate = symbol!(
            library,
            FPDFPage_GenerateContent,
            unsafe extern "system" fn(Handle) -> i32
        );
        let mut info = FormInfo::for_page(page_res.get(), page as i32);
        // SAFETY: all handles are live and used synchronously; the annotation
        // is closed before the form environment is released.
        unsafe {
            let form = Resource::new(init(self.handle.get(), &mut info), exit, || {
                "Cannot initialize PDFium form editing".into()
            })?;
            after_load(page_res.get(), form.get());
            let annot = get_annot(page_res.get(), field as i32);
            if annot.is_null() {
                before_close(page_res.get(), form.get());
                return Err(PdfError::InvalidPage);
            }
            let valid = subtype(annot) == 20
                && field_type(form.get(), annot) == 6
                && field_flags(form.get(), annot) & 1 == 0;
            if !valid {
                close_annot(annot);
                before_close(page_res.get(), form.get());
                return Err(PdfError::InvalidPage);
            }
            let mut rect = FsRectF {
                left: 0.0,
                top: 0.0,
                right: 0.0,
                bottom: 0.0,
            };
            if get_rect(annot, &mut rect) == 0 {
                close_annot(annot);
                before_close(page_res.get(), form.get());
                return Err(PdfError::Backend(
                    "Form field rectangle is unavailable".into(),
                ));
            }
            let x = f64::from((rect.left + rect.right) * 0.5);
            let y = f64::from((rect.top + rect.bottom) * 0.5);
            down(form.get(), page_res.get(), 0, x, y);
            up(form.get(), page_res.get(), 0, x, y);
            select_all(form.get(), page_res.get());
            let multiline = field_flags(form.get(), annot) & 4096 != 0;
            if text.is_empty() {
                on_char(form.get(), page_res.get(), 8, 0);
            } else {
                for unit in text.encode_utf16() {
                    if unit == 13 {
                        continue;
                    }
                    if unit == 10 {
                        if multiline {
                            on_char(form.get(), page_res.get(), 13, 0);
                        }
                        continue;
                    }
                    on_char(form.get(), page_res.get(), unit, 0);
                }
            }
            kill_focus(form.get());
            close_annot(annot);
            generate(page_res.get());
            before_close(page_res.get(), form.get());
        }
        Ok(())
    }

    fn add_ocr_text_layer(
        &mut self,
        page: u32,
        words: &[OcrWord],
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        if !self.editable {
            return Err(PdfError::Access(
                "The document permissions do not allow content editing".into(),
            ));
        }
        if page >= self.count || words.is_empty() || words.len() > 3_000 {
            return Err(PdfError::InvalidPage);
        }
        let total_chars: usize = words.iter().map(|word| word.text.chars().count()).sum();
        if total_chars == 0 || total_chars > MAX_CHARS_PER_PAGE {
            return Err(PdfError::InvalidPage);
        }
        if words.iter().any(|word| {
            word.text.chars().count() > 256
                || word.text.chars().any(|ch| ch.is_control())
                || ![word.x0, word.y0, word.x1, word.y1]
                    .iter()
                    .all(|value| value.is_finite())
                || word.x1 <= word.x0
                || word.y1 <= word.y0
                || word.x0 < -0.1
                || word.y0 < -0.1
                || word.x1 > 1.1
                || word.y1 > 1.1
        }) {
            return Err(PdfError::InvalidPage);
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let new_text = symbol!(
            library,
            FPDFPageObj_NewTextObj,
            unsafe extern "system" fn(Handle, *const c_char, f32) -> Handle
        );
        let set_text = symbol!(
            library,
            FPDFText_SetText,
            unsafe extern "system" fn(Handle, *const u16) -> i32
        );
        let set_mode = symbol!(
            library,
            FPDFTextObj_SetTextRenderMode,
            unsafe extern "system" fn(Handle, i32) -> i32
        );
        let set_matrix = symbol!(
            library,
            FPDFPageObj_SetMatrix,
            unsafe extern "system" fn(Handle, *const FsMatrix) -> i32
        );
        let insert = symbol!(
            library,
            FPDFPage_InsertObject,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let generate = symbol!(
            library,
            FPDFPage_GenerateContent,
            unsafe extern "system" fn(Handle) -> i32
        );
        let destroy = symbol!(library, FPDFPageObj_Destroy, Close);
        let to_page = symbol!(
            library,
            FPDF_DeviceToPage,
            unsafe extern "system" fn(
                Handle,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                *mut f64,
                *mut f64,
            ) -> i32
        );
        const DEVICE: i32 = 1_000_000;
        let map = |nx: f64, ny: f64| -> Result<(f64, f64), PdfError> {
            let dx = (nx.clamp(0.0, 1.0) * f64::from(DEVICE)).round() as i32;
            let dy = (ny.clamp(0.0, 1.0) * f64::from(DEVICE)).round() as i32;
            let (mut px, mut py) = (0.0, 0.0);
            // SAFETY: live page handle and bounded device coordinates.
            let ok = unsafe {
                to_page(
                    handle.get(),
                    0,
                    0,
                    DEVICE,
                    DEVICE,
                    0,
                    dx,
                    dy,
                    &mut px,
                    &mut py,
                )
            };
            if ok == 0 || !px.is_finite() || !py.is_finite() {
                Err(PdfError::Backend(
                    "PDFium could not map OCR coordinates".into(),
                ))
            } else {
                Ok((px, py))
            }
        };
        let mut added = 0usize;
        for word in words {
            cancel.check()?;
            let text = word.text.trim();
            if text.is_empty() {
                continue;
            }
            let (bx, by) = map(word.x0, word.y1)?;
            let (rx, ry) = map(word.x1, word.y1)?;
            let (tx, ty) = map(word.x0, word.y0)?;
            let width = (rx - bx).hypot(ry - by);
            let height = (bx - tx).hypot(by - ty);
            if width <= 0.01 || height <= 0.01 {
                continue;
            }
            let (ux, uy) = ((rx - bx) / width, (ry - by) / width);
            let (upx, upy) = ((tx - bx) / height, (ty - by) / height);
            let size = (height * 0.82).clamp(1.0, 200.0);
            let expected = text.chars().count() as f64 * size * 0.52;
            let scale_x = (width / expected.max(0.01)).clamp(0.2, 5.0);
            let matrix = FsMatrix {
                a: (ux * scale_x) as f32,
                b: (uy * scale_x) as f32,
                c: upx as f32,
                d: upy as f32,
                e: bx as f32,
                f: by as f32,
            };
            // SAFETY: document handle is live; font name is NUL terminated.
            let raw = unsafe { new_text(self.handle.get(), c"Helvetica".as_ptr(), size as f32) };
            if raw.is_null() {
                return Err(PdfError::Backend(
                    "PDFium could not create the OCR text object".into(),
                ));
            }
            let prepared = (|| -> Result<(), PdfError> {
                let mut utf16: Vec<u16> = text.encode_utf16().collect();
                utf16.push(0);
                // SAFETY: raw is live and utf16 is NUL terminated.
                if unsafe { set_text(raw, utf16.as_ptr()) } == 0 {
                    return Err(PdfError::Backend(
                        "PDFium could not set the OCR text".into(),
                    ));
                }
                // Render mode 3 is invisible/neither fill nor stroke.
                // SAFETY: raw is a live text object; enum value 3 is documented.
                if unsafe { set_mode(raw, 3) } == 0 {
                    return Err(PdfError::Backend(
                        "PDFium could not set invisible text mode".into(),
                    ));
                }
                // SAFETY: raw is live and matrix is a complete FS_MATRIX.
                if unsafe { set_matrix(raw, &matrix) } == 0 {
                    return Err(PdfError::Backend(
                        "PDFium could not place the OCR text".into(),
                    ));
                }
                Ok(())
            })();
            if let Err(error) = prepared {
                // SAFETY: raw is owned until FPDFPage_InsertObject takes it.
                unsafe { destroy(raw) };
                return Err(error);
            }
            // FPDFPage_InsertObject takes ownership and frees the object on failure.
            // SAFETY: page and raw are live; raw is not used after this call.
            if unsafe { insert(handle.get(), raw) } == 0 {
                return Err(PdfError::Backend(
                    "PDFium could not insert the OCR text object".into(),
                ));
            }
            added += 1;
        }
        if added == 0 {
            return Err(PdfError::InvalidPage);
        }
        // SAFETY: page is live and owns every inserted object.
        if unsafe { generate(handle.get()) } == 0 {
            return Err(PdfError::Backend(
                "PDFium could not regenerate the page content".into(),
            ));
        }
        self.bump_generation();
        cancel.check()?;
        Ok(())
    }

    fn compress_images(
        &mut self,
        max_dpi: u32,
        quality: u8,
        cancel: &Cancellation,
    ) -> Result<u32, PdfError> {
        cancel.check()?;
        if !(72..=600).contains(&max_dpi) || !(40..=95).contains(&quality) {
            return Err(PdfError::InvalidPage);
        }
        let mut images = 0u32;
        for page in 0..self.count {
            let mut start = 0u32;
            loop {
                cancel.check()?;
                let batch = self.compress_objects(page, max_dpi, quality, start, 8, cancel)?;
                images = images.saturating_add(batch.replaced);
                if batch.next >= batch.total || batch.next <= start {
                    break;
                }
                start = batch.next;
            }
        }
        Ok(images)
    }

    fn compress_objects(
        &mut self,
        page_index: u32,
        max_dpi: u32,
        quality: u8,
        start: u32,
        limit: u32,
        cancel: &Cancellation,
    ) -> Result<CompressBatch, PdfError> {
        cancel.check()?;
        if !(72..=600).contains(&max_dpi)
            || !(40..=95).contains(&quality)
            || page_index >= self.count
        {
            return Err(PdfError::InvalidPage);
        }
        let library = &self.runtime.library;
        let count_objects = symbol!(
            library,
            FPDFPage_CountObjects,
            unsafe extern "system" fn(Handle) -> i32
        );
        let get_object = symbol!(
            library,
            FPDFPage_GetObject,
            unsafe extern "system" fn(Handle, i32) -> Handle
        );
        let object_type = symbol!(
            library,
            FPDFPageObj_GetType,
            unsafe extern "system" fn(Handle) -> i32
        );
        let pixel_size = symbol!(
            library,
            FPDFImageObj_GetImagePixelSize,
            unsafe extern "system" fn(Handle, *mut u32, *mut u32) -> i32
        );
        let get_matrix = symbol!(
            library,
            FPDFPageObj_GetMatrix,
            unsafe extern "system" fn(Handle, *mut FsMatrix) -> i32
        );
        let set_matrix = symbol!(
            library,
            FPDFPageObj_SetMatrix,
            unsafe extern "system" fn(Handle, *const FsMatrix) -> i32
        );
        let get_bitmap = symbol!(
            library,
            FPDFImageObj_GetBitmap,
            unsafe extern "system" fn(Handle) -> Handle
        );
        let get_rendered = symbol!(
            library,
            FPDFImageObj_GetRenderedBitmap,
            unsafe extern "system" fn(Handle, Handle, Handle) -> Handle
        );
        let bitmap_width = symbol!(
            library,
            FPDFBitmap_GetWidth,
            unsafe extern "system" fn(Handle) -> i32
        );
        let bitmap_height = symbol!(
            library,
            FPDFBitmap_GetHeight,
            unsafe extern "system" fn(Handle) -> i32
        );
        let bitmap_stride = symbol!(
            library,
            FPDFBitmap_GetStride,
            unsafe extern "system" fn(Handle) -> i32
        );
        let bitmap_buffer = symbol!(
            library,
            FPDFBitmap_GetBuffer,
            unsafe extern "system" fn(Handle) -> *mut u8
        );
        let bitmap_format = symbol!(
            library,
            FPDFBitmap_GetFormat,
            unsafe extern "system" fn(Handle) -> i32
        );
        let destroy_bitmap = symbol!(library, FPDFBitmap_Destroy, Close);
        let load_jpeg = symbol!(
            library,
            FPDFImageObj_LoadJpegFileInline,
            unsafe extern "system" fn(*mut Handle, i32, Handle, *mut JpegFileAccess) -> i32
        );
        let new_image = symbol!(
            library,
            FPDFPageObj_NewImageObj,
            unsafe extern "system" fn(Handle) -> Handle
        );
        let insert_at = symbol!(
            library,
            FPDFPage_InsertObjectAtIndex,
            unsafe extern "system" fn(Handle, Handle, usize) -> i32
        );
        let remove_object = symbol!(
            library,
            FPDFPage_RemoveObject,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let destroy_object = symbol!(library, FPDFPageObj_Destroy, Close);
        let generate = symbol!(
            library,
            FPDFPage_GenerateContent,
            unsafe extern "system" fn(Handle) -> i32
        );
        let page = self.load_page(page_index, cancel)?;
        let total = unsafe { count_objects(page.get()) }.max(0) as u32;
        if start >= total || limit == 0 {
            return Ok(CompressBatch {
                next: total,
                total,
                replaced: 0,
            });
        }
        let end = start.saturating_add(limit).min(total);
        let mut changed = false;
        let mut processed = 0u32;
        for raw_index in start..end {
            cancel.check()?;
            let object_index = raw_index as i32;
            let object = unsafe { get_object(page.get(), object_index) };
            if object.is_null() || unsafe { object_type(object) } != 3 {
                continue;
            }
            let (mut orig_w, mut orig_h) = (0u32, 0u32);
            if unsafe { pixel_size(object, &mut orig_w, &mut orig_h) } == 0
                || orig_w == 0
                || orig_h == 0
                || orig_w > 12_000
                || orig_h > 12_000
            {
                continue;
            }
            let mut matrix = FsMatrix {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 0.0,
                f: 0.0,
            };
            if unsafe { get_matrix(object, &mut matrix) } == 0 {
                continue;
            }
            let display_w = f64::from(matrix.a).hypot(f64::from(matrix.b));
            let display_h = f64::from(matrix.c).hypot(f64::from(matrix.d));
            if !(display_w.is_finite()
                && display_h.is_finite()
                && display_w > 0.0
                && display_h > 0.0)
            {
                continue;
            }
            let target_w = (display_w / 72.0 * f64::from(max_dpi)).round().max(1.0);
            let target_h = (display_h / 72.0 * f64::from(max_dpi)).round().max(1.0);
            let scale = 1.0f64
                .min(target_w / f64::from(orig_w))
                .min(target_h / f64::from(orig_h));
            if scale >= 0.92 {
                continue;
            }
            // Skip images with transparency/soft masks: use the rendered
            // bitmap (which includes masks) and reject any non-opaque alpha.
            let rendered = unsafe { get_rendered(self.handle.get(), page.get(), object) };
            if rendered.is_null() {
                continue;
            }
            let transparent = unsafe {
                if matches!(bitmap_format(rendered), 4 | 5) {
                    let width = bitmap_width(rendered).max(0) as usize;
                    let height = bitmap_height(rendered).max(0) as usize;
                    let stride = bitmap_stride(rendered).max(0) as usize;
                    let buffer = bitmap_buffer(rendered);
                    let mut found = false;
                    if !buffer.is_null() {
                        for row in 0..height {
                            let line =
                                std::slice::from_raw_parts(buffer.add(row * stride), width * 4);
                            if line.as_chunks::<4>().0.iter().any(|pixel| pixel[3] != 255) {
                                found = true;
                                break;
                            }
                        }
                    }
                    found
                } else {
                    false
                }
            };
            unsafe { destroy_bitmap(rendered) };
            if transparent {
                continue;
            }
            let bitmap = unsafe { get_bitmap(object) };
            if bitmap.is_null() {
                continue;
            }
            let (bw, bh, bstride, bformat, bbuffer) = unsafe {
                (
                    bitmap_width(bitmap) as usize,
                    bitmap_height(bitmap) as usize,
                    bitmap_stride(bitmap) as usize,
                    bitmap_format(bitmap),
                    bitmap_buffer(bitmap) as usize as *const u8,
                )
            };
            if bw == 0 || bh == 0 || bbuffer.is_null() || !matches!(bformat, 2..=5) {
                unsafe { destroy_bitmap(bitmap) };
                continue;
            }
            let channels = if bformat == 2 { 3usize } else { 4usize };
            let mut source = vec![0u8; bw * bh * 4];
            // SAFETY: bitmap buffer has bw*bh pixels with stride at least bw*channels.
            unsafe {
                if bstride < bw * channels {
                    destroy_bitmap(bitmap);
                    continue;
                }
                for row in 0..bh {
                    let line =
                        std::slice::from_raw_parts(bbuffer.add(row * bstride), bw * channels);
                    for x in 0..bw {
                        let target = (row * bw + x) * 4;
                        if bformat == 2 {
                            source[target] = line[x * 3];
                            source[target + 1] = line[x * 3 + 1];
                            source[target + 2] = line[x * 3 + 2];
                            source[target + 3] = 255;
                        } else {
                            source[target] = line[x * 4];
                            source[target + 1] = line[x * 4 + 1];
                            source[target + 2] = line[x * 4 + 2];
                            source[target + 3] = if bformat == 3 { 255 } else { line[x * 4 + 3] };
                        }
                    }
                }
            }
            unsafe { destroy_bitmap(bitmap) };
            if bformat != 2
                && bformat != 3
                && source
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|pixel| pixel[3] != 255)
            {
                continue;
            }
            let new_w = (f64::from(orig_w) * scale).round().max(1.0) as usize;
            let new_h = (f64::from(orig_h) * scale).round().max(1.0) as usize;
            if new_w == 0 || new_h == 0 || new_w * new_h > 16_000_000 {
                continue;
            }
            let mut scaled = vec![0u8; new_w * new_h * 4];
            for y in 0..new_h {
                let y0 = y * bh / new_h;
                let y1 = ((y + 1) * bh).div_ceil(new_h).max(y0 + 1).min(bh);
                for x in 0..new_w {
                    let x0 = x * bw / new_w;
                    let x1 = ((x + 1) * bw).div_ceil(new_w).max(x0 + 1).min(bw);
                    let mut sum = [0u64; 4];
                    let mut total = 0u64;
                    for sy in y0..y1 {
                        for sx in x0..x1 {
                            let offset = (sy * bw + sx) * 4;
                            for channel in 0..4 {
                                sum[channel] += u64::from(source[offset + channel]);
                            }
                            total += 1;
                        }
                    }
                    let offset = (y * new_w + x) * 4;
                    for channel in 0..4 {
                        scaled[offset + channel] = (sum[channel] / total.max(1)) as u8;
                    }
                }
            }
            // encode_frame expects BGRA bottom-up rows.
            let mut bottom_up = vec![0u8; scaled.len()];
            for row in 0..new_h {
                let source_row = new_h - 1 - row;
                bottom_up[row * new_w * 4..(row + 1) * new_w * 4]
                    .copy_from_slice(&scaled[source_row * new_w * 4..(source_row + 1) * new_w * 4]);
            }
            let bytes = encode_jpeg_memory(new_w as i32, new_h as i32, &bottom_up, quality)
                .map_err(PdfError::Backend)?;
            let mut jpeg_source = JpegSource { data: &bytes };
            let mut access = JpegFileAccess {
                file_len: bytes.len() as c_ulong,
                get_block: jpeg_get_block,
                param: (&mut jpeg_source as *mut JpegSource<'_>).cast(),
            };
            // Replacing an existing image object in place does not persist in
            // PDFium; build a new image object and swap it at the same z-order.
            // SAFETY: all objects belong to the live page; the new object is
            // filled synchronously before insertion takes ownership.
            unsafe {
                let replacement = new_image(self.handle.get());
                if replacement.is_null() {
                    continue;
                }
                let loaded = load_jpeg(null_mut(), 0, replacement, &mut access);
                let placed = if loaded != 0 {
                    set_matrix(replacement, &matrix)
                } else {
                    0
                };
                if loaded == 0 || placed == 0 {
                    destroy_object(replacement);
                    continue;
                }
                if insert_at(page.get(), replacement, object_index as usize) == 0 {
                    continue;
                }
                if remove_object(page.get(), object) != 0 {
                    destroy_object(object);
                    let _ = generate(page.get());
                    changed = true;
                    processed += 1;
                }
            }
        }
        if changed {
            let _ = unsafe { generate(page.get()) };
        }
        if processed > 0 {
            self.bump_generation();
        }
        Ok(CompressBatch {
            next: end,
            total,
            replaced: processed,
        })
    }

    fn toggle_form_field(
        &mut self,
        page: u32,
        field: u32,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        if field > 4095 {
            return Err(PdfError::InvalidPage);
        }
        let library = &self.runtime.library;
        let page_res = self.load_page(page, cancel)?;
        let init = symbol!(
            library,
            FPDFDOC_InitFormFillEnvironment,
            unsafe extern "system" fn(Handle, *mut FormInfo) -> Handle
        );
        let exit = symbol!(library, FPDFDOC_ExitFormFillEnvironment, Close);
        let after_load = symbol!(
            library,
            FORM_OnAfterLoadPage,
            unsafe extern "system" fn(Handle, Handle)
        );
        let before_close = symbol!(
            library,
            FORM_OnBeforeClosePage,
            unsafe extern "system" fn(Handle, Handle)
        );
        let get_annot = symbol!(
            library,
            FPDFPage_GetAnnot,
            unsafe extern "system" fn(Handle, i32) -> Handle
        );
        let close_annot = symbol!(
            library,
            FPDFPage_CloseAnnot,
            unsafe extern "system" fn(Handle)
        );
        let subtype = symbol!(
            library,
            FPDFAnnot_GetSubtype,
            unsafe extern "system" fn(Handle) -> i32
        );
        let field_type = symbol!(
            library,
            FPDFAnnot_GetFormFieldType,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let field_flags = symbol!(
            library,
            FPDFAnnot_GetFormFieldFlags,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let get_rect = symbol!(
            library,
            FPDFAnnot_GetRect,
            unsafe extern "system" fn(Handle, *mut FsRectF) -> i32
        );
        let down = symbol!(
            library,
            FORM_OnLButtonDown,
            unsafe extern "system" fn(Handle, Handle, i32, f64, f64) -> i32
        );
        let up = symbol!(
            library,
            FORM_OnLButtonUp,
            unsafe extern "system" fn(Handle, Handle, i32, f64, f64) -> i32
        );
        let kill_focus = symbol!(
            library,
            FORM_ForceToKillFocus,
            unsafe extern "system" fn(Handle)
        );
        let generate = symbol!(
            library,
            FPDFPage_GenerateContent,
            unsafe extern "system" fn(Handle) -> i32
        );
        let mut info = FormInfo::for_page(page_res.get(), page as i32);
        // SAFETY: live handles; annotation closed before the form environment.
        unsafe {
            let form = Resource::new(init(self.handle.get(), &mut info), exit, || {
                "Cannot initialize PDFium form editing".into()
            })?;
            after_load(page_res.get(), form.get());
            let annot = get_annot(page_res.get(), field as i32);
            if annot.is_null() {
                before_close(page_res.get(), form.get());
                return Err(PdfError::InvalidPage);
            }
            let raw_type = field_type(form.get(), annot);
            let valid = subtype(annot) == 20
                && matches!(raw_type, 2 | 3)
                && field_flags(form.get(), annot) & 1 == 0;
            if !valid {
                close_annot(annot);
                before_close(page_res.get(), form.get());
                return Err(PdfError::InvalidPage);
            }
            let mut rect = FsRectF {
                left: 0.0,
                top: 0.0,
                right: 0.0,
                bottom: 0.0,
            };
            if get_rect(annot, &mut rect) == 0 {
                close_annot(annot);
                before_close(page_res.get(), form.get());
                return Err(PdfError::Backend(
                    "Form field rectangle is unavailable".into(),
                ));
            }
            let x = f64::from((rect.left + rect.right) * 0.5);
            let y = f64::from((rect.top + rect.bottom) * 0.5);
            down(form.get(), page_res.get(), 0, x, y);
            up(form.get(), page_res.get(), 0, x, y);
            kill_focus(form.get());
            close_annot(annot);
            generate(page_res.get());
            before_close(page_res.get(), form.get());
        }
        Ok(())
    }

    fn select_form_option(
        &mut self,
        page: u32,
        field: u32,
        option: u32,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        if field > 4095 || option > 255 {
            return Err(PdfError::InvalidPage);
        }
        let library = &self.runtime.library;
        let page_res = self.load_page(page, cancel)?;
        let init = symbol!(
            library,
            FPDFDOC_InitFormFillEnvironment,
            unsafe extern "system" fn(Handle, *mut FormInfo) -> Handle
        );
        let exit = symbol!(library, FPDFDOC_ExitFormFillEnvironment, Close);
        let after_load = symbol!(
            library,
            FORM_OnAfterLoadPage,
            unsafe extern "system" fn(Handle, Handle)
        );
        let before_close = symbol!(
            library,
            FORM_OnBeforeClosePage,
            unsafe extern "system" fn(Handle, Handle)
        );
        let get_annot = symbol!(
            library,
            FPDFPage_GetAnnot,
            unsafe extern "system" fn(Handle, i32) -> Handle
        );
        let close_annot = symbol!(
            library,
            FPDFPage_CloseAnnot,
            unsafe extern "system" fn(Handle)
        );
        let subtype = symbol!(
            library,
            FPDFAnnot_GetSubtype,
            unsafe extern "system" fn(Handle) -> i32
        );
        let field_type = symbol!(
            library,
            FPDFAnnot_GetFormFieldType,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let field_flags = symbol!(
            library,
            FPDFAnnot_GetFormFieldFlags,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let option_count = symbol!(
            library,
            FPDFAnnot_GetOptionCount,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let set_focus = symbol!(
            library,
            FORM_SetFocusedAnnot,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let set_selected = symbol!(
            library,
            FORM_SetIndexSelected,
            unsafe extern "system" fn(Handle, Handle, i32, i32) -> i32
        );
        let kill_focus = symbol!(
            library,
            FORM_ForceToKillFocus,
            unsafe extern "system" fn(Handle)
        );
        let generate = symbol!(
            library,
            FPDFPage_GenerateContent,
            unsafe extern "system" fn(Handle) -> i32
        );
        let mut info = FormInfo::for_page(page_res.get(), page as i32);
        // SAFETY: live handles; annotation closed before the form environment.
        unsafe {
            let form = Resource::new(init(self.handle.get(), &mut info), exit, || {
                "Cannot initialize PDFium form editing".into()
            })?;
            after_load(page_res.get(), form.get());
            let annot = get_annot(page_res.get(), field as i32);
            if annot.is_null() {
                before_close(page_res.get(), form.get());
                return Err(PdfError::InvalidPage);
            }
            let raw_type = field_type(form.get(), annot);
            let total = option_count(form.get(), annot);
            let valid = subtype(annot) == 20
                && matches!(raw_type, 4 | 5)
                && field_flags(form.get(), annot) & 1 == 0
                && option as i32 >= 0
                && (option as i32) < total;
            if !valid {
                close_annot(annot);
                before_close(page_res.get(), form.get());
                return Err(PdfError::InvalidPage);
            }
            let ok = set_focus(form.get(), annot) != 0
                && set_selected(form.get(), page_res.get(), option as i32, 1) != 0;
            kill_focus(form.get());
            close_annot(annot);
            before_close(page_res.get(), form.get());
            if !ok {
                return Err(PdfError::Backend(
                    "PDFium could not select the form option".into(),
                ));
            }
            generate(page_res.get());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_image_watermark(
        &mut self,
        image: &mut crate::engine::WatermarkImage,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        self.ensure_editable()?;
        cancel.check()?;
        self.watermark = None;
        if crate::engine::WatermarkImage::byte_len(image.width, image.height)
            != Some(image.pixels.len())
        {
            return Err(PdfError::InvalidPage);
        }
        let lib = &self.runtime.library;
        let create_doc = symbol!(
            lib,
            FPDF_CreateNewDocument,
            unsafe extern "system" fn() -> Handle
        );
        let close_doc = symbol!(lib, FPDF_CloseDocument, Close);
        let create_page = symbol!(
            lib,
            FPDFPage_New,
            unsafe extern "system" fn(Handle, i32, f64, f64) -> Handle
        );
        let close_page = symbol!(lib, FPDF_ClosePage, Close);
        let create_image = symbol!(
            lib,
            FPDFPageObj_NewImageObj,
            unsafe extern "system" fn(Handle) -> Handle
        );
        let create_bitmap = symbol!(
            lib,
            FPDFBitmap_CreateEx,
            unsafe extern "system" fn(i32, i32, i32, *mut u8, i32) -> Handle
        );
        let destroy_bitmap = symbol!(lib, FPDFBitmap_Destroy, Close);
        let destroy_image = symbol!(lib, FPDFPageObj_Destroy, Close);
        let set_bitmap = symbol!(
            lib,
            FPDFImageObj_SetBitmap,
            unsafe extern "system" fn(*mut Handle, i32, Handle, Handle) -> i32
        );
        let set_matrix = symbol!(
            lib,
            FPDFPageObj_SetMatrix,
            unsafe extern "system" fn(Handle, *const FsMatrix) -> i32
        );
        let insert = symbol!(
            lib,
            FPDFPage_InsertObject,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let import = symbol!(
            lib,
            FPDF_NewXObjectFromPage,
            unsafe extern "system" fn(Handle, Handle, i32) -> Handle
        );
        let close_xobject = symbol!(lib, FPDF_CloseXObject, Close);
        // SAFETY: each resource is scoped to its owning document. PDFium consumes objects on insertion.
        unsafe {
            let scratch = Resource::new(create_doc(), close_doc, || {
                "Cannot create watermark resource".into()
            })?;
            let page = Resource::new(create_page(scratch.get(), 0, 1.0, 1.0), close_page, || {
                "Cannot create watermark resource page".into()
            })?;
            let object = Resource::new(create_image(scratch.get()), destroy_image, || {
                "Cannot create watermark image".into()
            })?;
            let bitmap = Resource::new(
                create_bitmap(
                    image.width as i32,
                    image.height as i32,
                    4,
                    image.pixels.as_mut_ptr(),
                    image.width as i32 * 4,
                ),
                destroy_bitmap,
                || "Cannot allocate watermark bitmap".into(),
            )?;
            let matrix = FsMatrix {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 0.0,
                f: 0.0,
            };
            if set_bitmap(null_mut(), 0, object.get(), bitmap.get()) == 0
                || set_matrix(object.get(), &matrix) == 0
            {
                return Err(PdfError::Unsupported);
            }
            let raw = object.get();
            std::mem::forget(object);
            if insert(page.get(), raw) == 0 {
                return Err(PdfError::Unsupported);
            }
            generate_page_content(page.get(), lib)?;
            let shared = Resource::new(
                import(self.handle.get(), scratch.get(), 0),
                close_xobject,
                || "Cannot import watermark resource".into(),
            )?;
            self.watermark = Some((shared, f64::from(image.height) / f64::from(image.width)));
        }
        Ok(())
    }

    fn place_image_watermark(
        &mut self,
        page: u32,
        placement: crate::engine::WatermarkPlacement,
        scale: f64,
        last: bool,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        self.ensure_editable()?;
        if placement.position >= 9
            || !(0.0..=35.0).contains(&placement.margin)
            || !(-180.0..=180.0).contains(&placement.rotation)
            || !(5.0..=100.0).contains(&scale)
        {
            return Err(PdfError::InvalidPage);
        }
        let page = self.load_page(page, cancel)?;
        let lib = &self.runtime.library;
        let (shared, aspect) = self.watermark.as_ref().ok_or(PdfError::Unsupported)?;
        let size = self.dimensions(&page)?;
        let [pw, ph] = [size.width_points, size.height_points];
        let width = pw.min(ph) * scale / 100.0;
        let height = width * aspect;
        let ([cx, cy], fit) = placement.layout([pw, ph], [width, height]);
        let (sin, cos) = placement.rotation.to_radians().sin_cos();
        let map = |u: f64, v: f64| {
            display_to_page(
                page.get(),
                lib,
                (cx + fit * (u * cos - v * sin)) / pw,
                (cy + fit * (u * sin + v * cos)) / ph,
            )
        };
        let bl = map(-width / 2.0, height / 2.0)?;
        let br = map(width / 2.0, height / 2.0)?;
        let tl = map(-width / 2.0, -height / 2.0)?;
        let matrix = FsMatrix {
            a: (br.0 - bl.0) as f32,
            b: (br.1 - bl.1) as f32,
            c: (tl.0 - bl.0) as f32,
            d: (tl.1 - bl.1) as f32,
            e: bl.0 as f32,
            f: bl.1 as f32,
        };
        let form = symbol!(
            lib,
            FPDF_NewFormObjectFromXObject,
            unsafe extern "system" fn(Handle) -> Handle
        );
        let destroy = symbol!(lib, FPDFPageObj_Destroy, Close);
        let set_matrix = symbol!(
            lib,
            FPDFPageObj_SetMatrix,
            unsafe extern "system" fn(Handle, *const FsMatrix) -> i32
        );
        let insert = symbol!(
            lib,
            FPDFPage_InsertObject,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        // SAFETY: the shared resource belongs to this document and each placement owns its form.
        unsafe {
            let object = Resource::new(form(shared.get()), destroy, || {
                "Cannot create watermark placement".into()
            })?;
            let raw = object.get();
            if set_matrix(raw, &matrix) == 0 {
                return Err(PdfError::Unsupported);
            }
            std::mem::forget(object);
            if insert(page.get(), raw) == 0 {
                return Err(PdfError::Unsupported);
            }
        }
        generate_page_content(page.get(), lib)?;
        if last {
            self.watermark = None;
        }
        self.bump_generation();
        Ok(())
    }

    fn insert_image(
        &mut self,
        page: u32,
        data: &[u8],
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        if !self.editable {
            return Err(PdfError::Access(
                "The document permissions do not allow content editing".into(),
            ));
        }
        if page >= self.count {
            return Err(PdfError::InvalidPage);
        }
        if data.is_empty()
            || data.len() > MAX_IMAGE_BYTES
            || image_dimensions(data).is_none()
            || !x.is_finite()
            || !y.is_finite()
            || !width.is_finite()
            || !height.is_finite()
            || !(0.0..=1.0).contains(&x)
            || !(0.0..=1.0).contains(&y)
            || width <= 0.0
            || height <= 0.0
            || x + width > 1.0001
            || y + height > 1.0001
        {
            return Err(PdfError::InvalidPage);
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let new_image = symbol!(
            library,
            FPDFPageObj_NewImageObj,
            unsafe extern "system" fn(Handle) -> Handle
        );
        let load_jpeg = symbol!(
            library,
            FPDFImageObj_LoadJpegFileInline,
            unsafe extern "system" fn(*mut Handle, i32, Handle, *mut JpegFileAccess) -> i32
        );
        let create_bitmap = symbol!(
            library,
            FPDFBitmap_CreateEx,
            unsafe extern "system" fn(i32, i32, i32, *mut u8, i32) -> Handle
        );
        let bitmap_buffer = symbol!(
            library,
            FPDFBitmap_GetBuffer,
            unsafe extern "system" fn(Handle) -> *mut u8
        );
        let bitmap_stride = symbol!(
            library,
            FPDFBitmap_GetStride,
            unsafe extern "system" fn(Handle) -> i32
        );
        let destroy_bitmap = symbol!(library, FPDFBitmap_Destroy, Close);
        let set_bitmap = symbol!(
            library,
            FPDFImageObj_SetBitmap,
            unsafe extern "system" fn(*mut Handle, i32, Handle, Handle) -> i32
        );
        let set_matrix = symbol!(
            library,
            FPDFPageObj_SetMatrix,
            unsafe extern "system" fn(Handle, *const FsMatrix) -> i32
        );
        let insert = symbol!(
            library,
            FPDFPage_InsertObject,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let generate = symbol!(
            library,
            FPDFPage_GenerateContent,
            unsafe extern "system" fn(Handle) -> i32
        );
        let destroy = symbol!(library, FPDFPageObj_Destroy, Close);
        let to_page = symbol!(
            library,
            FPDF_DeviceToPage,
            unsafe extern "system" fn(
                Handle,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                *mut f64,
                *mut f64,
            ) -> i32
        );
        const DEVICE: i32 = 1_000_000;
        let map = |nx: f64, ny: f64| -> Result<(f64, f64), PdfError> {
            let dx = (nx.clamp(0.0, 1.0) * f64::from(DEVICE)).round() as i32;
            let dy = (ny.clamp(0.0, 1.0) * f64::from(DEVICE)).round() as i32;
            let (mut px, mut py) = (0.0, 0.0);
            // SAFETY: live page handle and bounded device coordinates.
            let ok = unsafe {
                to_page(
                    handle.get(),
                    0,
                    0,
                    DEVICE,
                    DEVICE,
                    0,
                    dx,
                    dy,
                    &mut px,
                    &mut py,
                )
            };
            if ok == 0 || !px.is_finite() || !py.is_finite() {
                Err(PdfError::Backend(
                    "PDFium could not map image coordinates".into(),
                ))
            } else {
                Ok((px, py))
            }
        };
        let top_left = map(x, y)?;
        let top_right = map(x + width, y)?;
        let bottom_left = map(x, y + height)?;
        let matrix = FsMatrix {
            a: (top_right.0 - top_left.0) as f32,
            b: (top_right.1 - top_left.1) as f32,
            c: (top_left.0 - bottom_left.0) as f32,
            d: (top_left.1 - bottom_left.1) as f32,
            e: bottom_left.0 as f32,
            f: bottom_left.1 as f32,
        };
        // SAFETY: document handle is live.
        let raw = unsafe { new_image(self.handle.get()) };
        if raw.is_null() {
            return Err(PdfError::Backend(
                "PDFium could not create the image object".into(),
            ));
        }
        let is_png = data.starts_with(&[0x89, b'P', b'N', b'G', 13, 10, 26, 10]);
        let prepared = (|| -> Result<(), PdfError> {
            if is_png {
                let decoded = crate::png::decode_rgba(data)
                    .map_err(|reason| PdfError::Backend(format!("PNG decode failed: {reason}")))?;
                let (bitmap_width, bitmap_height) = (decoded.width as i32, decoded.height as i32);
                // SAFETY: PDFium owns the new bitmap buffer (null external scan).
                let bitmap_ptr =
                    unsafe { create_bitmap(bitmap_width, bitmap_height, 4, null_mut(), 0) };
                let bitmap = Resource::new(bitmap_ptr, destroy_bitmap, || {
                    "PDFium could not allocate the PNG bitmap".into()
                })?;
                // SAFETY: bitmap is live while stride and buffer are queried.
                let (stride, buffer) =
                    unsafe { (bitmap_stride(bitmap.get()), bitmap_buffer(bitmap.get())) };
                let row_bytes = decoded.width as usize * 4;
                if buffer.is_null() || stride < row_bytes as i32 {
                    return Err(PdfError::Backend(
                        "PDFium returned an invalid PNG bitmap".into(),
                    ));
                }
                let stride = stride as usize;
                for row in 0..decoded.height as usize {
                    let source = &decoded.pixels[row * row_bytes..(row + 1) * row_bytes];
                    // SAFETY: bitmap owns the buffer for its full height and
                    // stride; row_bytes fits in one row. PDFium BGRA uses
                    // blue, green, red, alpha byte order.
                    let target = unsafe {
                        std::slice::from_raw_parts_mut(buffer.add(row * stride), row_bytes)
                    };
                    for pixel in 0..decoded.width as usize {
                        target[pixel * 4] = source[pixel * 4 + 2];
                        target[pixel * 4 + 1] = source[pixel * 4 + 1];
                        target[pixel * 4 + 2] = source[pixel * 4];
                        target[pixel * 4 + 3] = source[pixel * 4 + 3];
                    }
                }
                let mut pages = [handle.get()];
                // SAFETY: raw and bitmap are live; pages points to the live
                // page handle. PDFium copies/retains the bitmap data in the
                // image object before FPDFBitmap_Destroy runs.
                if unsafe { set_bitmap(pages.as_mut_ptr(), 1, raw, bitmap.get()) } == 0 {
                    return Err(PdfError::Backend(
                        "PDFium could not load the PNG image".into(),
                    ));
                }
            } else {
                let mut source = JpegSource { data };
                let mut access = JpegFileAccess {
                    file_len: data.len() as c_ulong,
                    get_block: jpeg_get_block,
                    param: (&mut source as *mut JpegSource<'_>).cast(),
                };
                // SAFETY: raw is live; the inline variant copies the JPEG bytes
                // synchronously before access and source are dropped.
                if unsafe { load_jpeg(null_mut(), 0, raw, &mut access) } == 0 {
                    return Err(PdfError::Backend(
                        "PDFium could not load the JPEG image".into(),
                    ));
                }
            }
            // SAFETY: raw is live and matrix is a complete FS_MATRIX.
            if unsafe { set_matrix(raw, &matrix) } == 0 {
                return Err(PdfError::Backend(
                    "PDFium could not place the image object".into(),
                ));
            }
            Ok(())
        })();
        if let Err(error) = prepared {
            // SAFETY: raw is owned until FPDFPage_InsertObject takes it.
            unsafe { destroy(raw) };
            return Err(error);
        }
        // FPDFPage_InsertObject takes ownership and frees the object on failure.
        // SAFETY: page and raw are live; raw is not used after this call.
        if unsafe { insert(handle.get(), raw) } == 0 {
            return Err(PdfError::Backend(
                "PDFium could not insert the image object".into(),
            ));
        }
        // SAFETY: page is live and owns the inserted object.
        if unsafe { generate(handle.get()) } == 0 {
            return Err(PdfError::Backend(
                "PDFium could not regenerate the page content".into(),
            ));
        }
        self.bump_generation();
        cancel.check()?;
        Ok(())
    }

    fn list_page_objects(
        &mut self,
        page: u32,
        cancel: &Cancellation,
    ) -> Result<Vec<PageObjectInfo>, PdfError> {
        cancel.check()?;
        if page >= self.count {
            return Err(PdfError::InvalidPage);
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let count = symbol!(
            library,
            FPDFPage_CountObjects,
            unsafe extern "system" fn(Handle) -> i32
        );
        // SAFETY: page is live.
        let total = unsafe { count(handle.get()) };
        if total < 0 {
            return Err(PdfError::Backend(
                "PDFium could not enumerate page objects".into(),
            ));
        }
        let total = total as usize;
        if total > MAX_PAGE_OBJECTS {
            return Err(PdfError::Backend(
                "Page has too many objects to list safely".into(),
            ));
        }
        if total == 0 {
            return Ok(Vec::new());
        }
        let load_text = symbol!(
            library,
            FPDFText_LoadPage,
            unsafe extern "system" fn(Handle) -> Handle
        );
        let close_text = symbol!(library, FPDFText_ClosePage, Close);
        // SAFETY: page is live; the text page is only used on this stack.
        let text_page = Resource::new(unsafe { load_text(handle.get()) }, close_text, || {
            "Cannot load page text for object inspection".into()
        })?;
        let get_object = symbol!(
            library,
            FPDFPage_GetObject,
            unsafe extern "system" fn(Handle, i32) -> Handle
        );
        let get_type = symbol!(
            library,
            FPDFPageObj_GetType,
            unsafe extern "system" fn(Handle) -> i32
        );
        let has_transparency = symbol!(
            library,
            FPDFPageObj_HasTransparency,
            unsafe extern "system" fn(Handle) -> i32
        );
        let get_matrix = symbol!(
            library,
            FPDFPageObj_GetMatrix,
            unsafe extern "system" fn(Handle, *mut FsMatrix) -> i32
        );
        let get_fill = symbol!(
            library,
            FPDFPageObj_GetFillColor,
            unsafe extern "system" fn(Handle, *mut u32, *mut u32, *mut u32, *mut u32) -> i32
        );
        let get_text = symbol!(
            library,
            FPDFTextObj_GetText,
            unsafe extern "system" fn(Handle, Handle, *mut u16, c_ulong) -> c_ulong
        );
        let get_font = symbol!(
            library,
            FPDFTextObj_GetFont,
            unsafe extern "system" fn(Handle) -> Handle
        );
        let get_font_size = symbol!(
            library,
            FPDFTextObj_GetFontSize,
            unsafe extern "system" fn(Handle, *mut f32) -> i32
        );
        let get_font_name = symbol!(
            library,
            FPDFFont_GetBaseFontName,
            unsafe extern "system" fn(Handle, *mut c_char, usize) -> usize
        );
        let get_pixel_size = symbol!(
            library,
            FPDFImageObj_GetImagePixelSize,
            unsafe extern "system" fn(Handle, *mut u32, *mut u32) -> i32
        );
        let generation = self.generation();
        let mut objects = Vec::with_capacity(total);
        for index in 0..total {
            cancel.check()?;
            // SAFETY: index is in range; returned object is owned by page.
            let raw = unsafe { get_object(handle.get(), index as i32) };
            if raw.is_null() {
                return Err(PdfError::Backend(
                    "PDFium returned an invalid page object".into(),
                ));
            }
            // SAFETY: raw is a live page object; type is a documented enum.
            let kind = match unsafe { get_type(raw) } {
                1 => PageObjectKind::Text,
                2 => PageObjectKind::Path,
                3 => PageObjectKind::Image,
                4 => PageObjectKind::Shading,
                5 => PageObjectKind::Form,
                _ => PageObjectKind::Unknown,
            };
            let form_image = if kind == PageObjectKind::Form {
                watermark_form_image(raw, library)
            } else {
                None
            };
            let bounds = object_bounds_normalized(handle.get(), raw, library)?;
            let mut raw_matrix = FsMatrix {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 0.0,
                f: 0.0,
            };
            // SAFETY: raw is live and raw_matrix is a complete FS_MATRIX.
            if unsafe { get_matrix(raw, &mut raw_matrix) } == 0
                || ![
                    raw_matrix.a,
                    raw_matrix.b,
                    raw_matrix.c,
                    raw_matrix.d,
                    raw_matrix.e,
                    raw_matrix.f,
                ]
                .iter()
                .all(|value| value.is_finite())
            {
                return Err(PdfError::Backend(
                    "Page object has an invalid transformation matrix".into(),
                ));
            }
            let matrix = [
                raw_matrix.a,
                raw_matrix.b,
                raw_matrix.c,
                raw_matrix.d,
                raw_matrix.e,
                raw_matrix.f,
            ];
            let mut text = None;
            let mut truncated = false;
            let mut font = None;
            let mut font_size = None;
            let mut color = None;
            let mut pixel_size = None;
            let mut transparent = unsafe { has_transparency(raw) } != 0;
            let (mut red, mut green, mut blue, mut alpha) = (0u32, 0u32, 0u32, 255u32);
            // SAFETY: raw is live and output pointers are valid.
            if unsafe { get_fill(raw, &mut red, &mut green, &mut blue, &mut alpha) } != 0 {
                color = Some(AnnotationColor {
                    red: red.min(255) as u8,
                    green: green.min(255) as u8,
                    blue: blue.min(255) as u8,
                    alpha: alpha.min(255) as u8,
                });
            }
            if kind == PageObjectKind::Text {
                // SAFETY: raw is a text object and text_page is live.
                let required = unsafe { get_text(raw, text_page.get(), null_mut(), 0) } as usize;
                if required > 2 {
                    // FPDFTextObj_GetText fails when the buffer is smaller than
                    // the full text, so read the bounded full text and truncate
                    // only for display. Huge objects stay read-only with an empty
                    // descriptor.
                    let max_bytes = 1024 * 1024;
                    if required > max_bytes {
                        text = Some(String::new());
                        truncated = true;
                    } else {
                        let mut buffer = vec![0u16; required.div_ceil(2)];
                        // SAFETY: buffer has `required` bytes up to the 1 MiB bound.
                        let written = unsafe {
                            get_text(
                                raw,
                                text_page.get(),
                                buffer.as_mut_ptr(),
                                (buffer.len() * 2) as c_ulong,
                            )
                        } as usize;
                        let take = (written / 2).min(buffer.len());
                        let decoded = String::from_utf16_lossy(&buffer[..take]);
                        let full: String = decoded.chars().filter(|ch| *ch != '\0').collect();
                        let clean: String = full.chars().take(MAX_OBJECT_TEXT_CHARS).collect();
                        truncated = full.chars().count() > MAX_OBJECT_TEXT_CHARS;
                        text = Some(clean);
                    }
                } else {
                    text = Some(String::new());
                }
                // SAFETY: raw is a live text object; font is borrowed from it.
                let font_handle = unsafe { get_font(raw) };
                if !font_handle.is_null() {
                    let mut name = [0u8; 128];
                    // SAFETY: output buffer is valid and bounded.
                    let written =
                        unsafe { get_font_name(font_handle, name.as_mut_ptr().cast(), name.len()) };
                    if written > 1 {
                        let len = (written - 1).min(name.len() - 1);
                        let end = name[..len]
                            .iter()
                            .position(|byte| *byte == 0)
                            .unwrap_or(len);
                        let value = String::from_utf8_lossy(&name[..end]).into_owned();
                        if !value.is_empty() {
                            font = Some(value);
                        }
                    }
                }
                let mut size = 0.0f32;
                // SAFETY: raw is a text object and size is valid.
                if unsafe { get_font_size(raw, &mut size) } != 0 && size.is_finite() && size > 0.0 {
                    font_size = Some(size);
                }
            } else if kind == PageObjectKind::Image || form_image.is_some() {
                let (mut width, mut height) = (0u32, 0u32);
                // SAFETY: raw is an image object and output pointers are valid.
                if unsafe { get_pixel_size(form_image.unwrap_or(raw), &mut width, &mut height) }
                    != 0
                    && width > 0
                    && height > 0
                    && width <= 64_000
                    && height <= 64_000
                {
                    pixel_size = Some((width, height));
                }
                if !transparent {
                    // SAFETY: querying transparency is side-effect free.
                    transparent = unsafe { has_transparency(raw) } != 0;
                }
            }
            let movable = matches!(kind, PageObjectKind::Text | PageObjectKind::Image)
                || form_image.is_some();
            let resizable = kind == PageObjectKind::Image
                || form_image.is_some()
                || (kind == PageObjectKind::Text
                    && style_size_available(library)
                    && font_size.is_some());
            // A descriptor cut at MAX_OBJECT_TEXT_CHARS must stay read-only so
            // editing the visible prefix cannot destroy the hidden remainder.
            let text_editable = kind == PageObjectKind::Text
                && !truncated
                && text
                    .as_deref()
                    .is_some_and(|value| !value.is_empty() && !value.contains(['\r', '\n']))
                && font.is_some();
            let style_edits: u8 = if kind == PageObjectKind::Text {
                text_style_capabilities(
                    raw,
                    library,
                    text.as_deref().filter(|_| {
                        text_editable && !transparent && color.is_some() && font_size.is_some()
                    }),
                )
            } else {
                0
            };
            objects.push(PageObjectInfo {
                page,
                generation,
                index: index as u32,
                kind,
                bounds,
                matrix,
                text,
                font,
                font_size,
                color,
                pixel_size,
                transparent,
                movable,
                resizable,
                text_editable,
                style_edits,
            });
        }
        Ok(objects)
    }

    fn move_object(
        &mut self,
        page: u32,
        index: u32,
        generation: u64,
        dx: f64,
        dy: f64,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        self.move_object_rotated(page, index, generation, dx, dy, 0.0, cancel)
    }

    fn move_object_rotated(
        &mut self,
        page: u32,
        index: u32,
        generation: u64,
        dx: f64,
        dy: f64,
        rotation: f64,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        self.ensure_editable()?;
        self.check_object_generation(generation)?;
        if page >= self.count
            || !dx.is_finite()
            || !dy.is_finite()
            || dx.abs() > 1.0
            || dy.abs() > 1.0
            || !(-180.0..=180.0).contains(&rotation)
        {
            return Err(PdfError::InvalidPage);
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let raw = page_object(handle.get(), index, library)?;
        if !object_can_move(raw, library)? {
            return Err(PdfError::Unsupported);
        }
        let (e, f) = display_delta_to_page(handle.get(), library, dx, dy)?;
        let transform = symbol!(
            library,
            FPDFPageObj_TransformF,
            unsafe extern "system" fn(Handle, *const FsMatrix) -> i32
        );
        let (sin, cos) = (-rotation.to_radians()).sin_cos();
        let (cx, cy) = if rotation == 0.0 {
            (0.0, 0.0)
        } else {
            let bounds = object_bounds_normalized(handle.get(), raw, library)?;
            display_to_page(
                handle.get(),
                library,
                (bounds.left + bounds.right) / 2.0,
                (bounds.top + bounds.bottom) / 2.0,
            )?
        };
        let matrix = FsMatrix {
            a: cos as f32,
            b: sin as f32,
            c: -sin as f32,
            d: cos as f32,
            e: (e + cx - cos * cx + sin * cy) as f32,
            f: (f + cy - sin * cx - cos * cy) as f32,
        };
        if !matrix.a.is_finite()
            || !matrix.d.is_finite()
            || !matrix.e.is_finite()
            || !matrix.f.is_finite()
        {
            return Err(PdfError::Backend("Invalid object translation".into()));
        }
        let original = object_matrix(raw, library)?;
        let set_matrix = symbol!(
            library,
            FPDFPageObj_SetMatrix,
            unsafe extern "system" fn(Handle, *const FsMatrix) -> i32
        );
        // SAFETY: raw is live and matrix is a complete FS_MATRIX.
        if unsafe { transform(raw, &matrix) } == 0 {
            return Err(PdfError::Backend(
                "PDFium could not move the page object".into(),
            ));
        }
        if let Err(error) = object_bounds_normalized(handle.get(), raw, library)
            .and_then(|_| generate_page_content(handle.get(), library))
        {
            // SAFETY: restore the valid matrix of this same live object.
            unsafe {
                set_matrix(raw, &original);
            }
            let _ = generate_page_content(handle.get(), library);
            return Err(error);
        }
        self.bump_generation();
        cancel.check()?;
        Ok(())
    }

    fn scale_object(
        &mut self,
        page: u32,
        index: u32,
        generation: u64,
        sx: f64,
        sy: f64,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        self.ensure_editable()?;
        self.check_object_generation(generation)?;
        if page >= self.count
            || !sx.is_finite()
            || !sy.is_finite()
            || !(0.05..=20.0).contains(&sx)
            || !(0.05..=20.0).contains(&sy)
        {
            return Err(PdfError::InvalidPage);
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let raw = page_object(handle.get(), index, library)?;
        let kind = object_kind(raw, library)?;
        if kind == PageObjectKind::Text && sx == sy {
            let get_size = symbol!(
                library,
                FPDFTextObj_GetFontSize,
                unsafe extern "system" fn(Handle, *mut f32) -> i32
            );
            let set_size = symbol!(
                library,
                FPDFTextObj_SetFontSize,
                unsafe extern "system" fn(Handle, f32) -> i32
            );
            let set_matrix = symbol!(
                library,
                FPDFPageObj_SetMatrix,
                unsafe extern "system" fn(Handle, *const FsMatrix) -> i32
            );
            let original = object_matrix(raw, library)?;
            let bounds = object_bounds_normalized(handle.get(), raw, library)?;
            let (x, y) = display_to_page(handle.get(), library, bounds.left, bounds.top)?;
            let scaled = FsMatrix {
                e: (x + sx * (f64::from(original.e) - x)) as f32,
                f: (y + sx * (f64::from(original.f) - y)) as f32,
                ..original
            };
            let mut points = 0.0;
            // SAFETY: raw is live text and the output plus both matrices are valid.
            unsafe {
                if get_size(raw, &mut points) == 0
                    || !points.is_finite()
                    || points <= 0.0
                    || f64::from(points) * sx > 10_000.0
                    || set_size(raw, (f64::from(points) * sx) as f32) == 0
                {
                    return Err(PdfError::Unsupported);
                }
                let result = if set_matrix(raw, &scaled) == 0 {
                    Err(PdfError::Unsupported)
                } else {
                    generate_page_content(handle.get(), library)
                };
                if let Err(error) = result {
                    set_size(raw, points);
                    set_matrix(raw, &original);
                    let _ = generate_page_content(handle.get(), library);
                    return Err(error);
                }
            }
            self.bump_generation();
            return Ok(());
        }
        let shared_image = watermark_form_image(raw, library).is_some();
        if kind != PageObjectKind::Image && !shared_image {
            return Err(PdfError::Unsupported);
        }
        let mut raw_matrix = object_matrix(raw, library)?;
        let simple = raw_matrix.b.abs() < 1e-4
            && raw_matrix.c.abs() < 1e-4
            && raw_matrix.a.abs() > 1e-4
            && raw_matrix.d.abs() > 1e-4;
        if sx != sy && (!simple || shared_image) {
            return Err(PdfError::Unsupported);
        }
        let bounds = object_bounds_normalized(handle.get(), raw, library)?;
        let (ax, ay) = display_to_page(handle.get(), library, bounds.left, bounds.top)?;
        let (ux, uy, vx, vy) = display_axes_in_page(handle.get(), library)?;
        let det = ux * vy - uy * vx;
        if !det.is_finite() || det.abs() < 1e-9 {
            return Err(PdfError::Backend("Invalid page coordinate system".into()));
        }
        let m00 = (ux * sx * vy - vx * sy * uy) / det;
        let m01 = (-ux * sx * vx + vx * sy * ux) / det;
        let m10 = (uy * sx * vy - vy * sy * uy) / det;
        let m11 = (-uy * sx * vx + vy * sy * ux) / det;
        let determinant = m00 * m11 - m01 * m10;
        if ![m00, m01, m10, m11].iter().all(|v| v.is_finite())
            || !determinant.is_finite()
            || determinant.abs() < 1e-9
        {
            return Err(PdfError::Backend("Invalid image scale matrix".into()));
        }
        let matrix = FsMatrix {
            a: m00 as f32,
            b: m10 as f32,
            c: m01 as f32,
            d: m11 as f32,
            e: (ax - (m00 * ax + m01 * ay)) as f32,
            f: (ay - (m10 * ax + m11 * ay)) as f32,
        };
        if ![matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f]
            .iter()
            .all(|value| value.is_finite())
        {
            return Err(PdfError::Backend("Invalid image scale matrix".into()));
        }
        let transform = symbol!(
            library,
            FPDFPageObj_TransformF,
            unsafe extern "system" fn(Handle, *const FsMatrix) -> i32
        );
        // SAFETY: raw is live and matrix is a complete FS_MATRIX.
        if unsafe { transform(raw, &matrix) } == 0 {
            return Err(PdfError::Backend(
                "PDFium could not scale the image object".into(),
            ));
        }
        generate_page_content(handle.get(), library)?;
        raw_matrix = object_matrix(raw, library)?;
        let new_bounds = object_bounds_normalized(handle.get(), raw, library)?;
        if !new_bounds.is_valid() {
            return Err(PdfError::Backend(
                "Invalid image bounds after scaling".into(),
            ));
        }
        let _ = raw_matrix;
        self.bump_generation();
        cancel.check()?;
        Ok(())
    }

    fn remove_object(
        &mut self,
        page: u32,
        index: u32,
        generation: u64,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        self.ensure_editable()?;
        self.check_object_generation(generation)?;
        if page >= self.count {
            return Err(PdfError::InvalidPage);
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let raw = page_object(handle.get(), index, library)?;
        if !object_can_move(raw, library)? {
            return Err(PdfError::Unsupported);
        }
        let remove = symbol!(
            library,
            FPDFPage_RemoveObject,
            unsafe extern "system" fn(Handle, Handle) -> i32
        );
        let destroy = symbol!(library, FPDFPageObj_Destroy, Close);
        // SAFETY: raw is owned by page; on success ownership transfers to us.
        if unsafe { remove(handle.get(), raw) } == 0 {
            return Err(PdfError::Backend(
                "PDFium could not remove the page object".into(),
            ));
        }
        // SAFETY: ownership was transferred by FPDFPage_RemoveObject.
        unsafe { destroy(raw) };
        generate_page_content(handle.get(), library)?;
        self.bump_generation();
        cancel.check()?;
        Ok(())
    }

    fn edit_text_style(
        &mut self,
        page: u32,
        index: u32,
        generation: u64,
        edit: TextStyleEdit,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        self.ensure_editable()?;
        self.check_object_generation(generation)?;
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let raw = page_object(handle.get(), index, library)?;
        if object_kind(raw, library)? != PageObjectKind::Text {
            return Err(PdfError::Unsupported);
        }
        let text = if matches!(edit, TextStyleEdit::Font(_)) {
            Some(read_text_object(raw, handle.get(), library)?)
        } else {
            None
        };
        if text_style_capabilities(raw, library, text.as_deref()) & edit.flag() == 0 {
            return Err(PdfError::Unsupported);
        }
        match edit {
            TextStyleEdit::Font(font) => {
                replace_text_font(
                    self.handle.get(),
                    handle.get(),
                    library,
                    raw,
                    index,
                    font,
                    text.as_deref().ok_or(PdfError::Unsupported)?,
                )?;
            }
            TextStyleEdit::Size(size) => {
                if !size.is_finite() || !(4.0..=144.0).contains(&size) {
                    return Err(PdfError::InvalidPage);
                }
                let get = symbol!(
                    library,
                    FPDFTextObj_GetFontSize,
                    unsafe extern "system" fn(Handle, *mut f32) -> i32
                );
                let set = symbol!(
                    library,
                    FPDFTextObj_SetFontSize,
                    unsafe extern "system" fn(Handle, f32) -> i32
                );
                let mut original = 0.0;
                // SAFETY: raw is a live text object; getters receive valid output storage.
                if unsafe { get(raw, &mut original) == 0 || set(raw, size) == 0 } {
                    return Err(PdfError::Unsupported);
                }
                if let Err(error) = generate_page_content(handle.get(), library) {
                    unsafe {
                        set(raw, original);
                    }
                    let _ = generate_page_content(handle.get(), library);
                    return Err(error);
                }
            }
            TextStyleEdit::Color(color) => {
                let original = object_fill(raw, library).ok_or(PdfError::Unsupported)?;
                let set = symbol!(
                    library,
                    FPDFPageObj_SetFillColor,
                    unsafe extern "system" fn(Handle, u32, u32, u32, u32) -> i32
                );
                let apply = |color: AnnotationColor| {
                    // SAFETY: raw is live and channels are bounded.
                    unsafe {
                        set(
                            raw,
                            color.red.into(),
                            color.green.into(),
                            color.blue.into(),
                            color.alpha.into(),
                        ) != 0
                    }
                };
                if !apply(AnnotationColor {
                    alpha: original.alpha,
                    ..color
                }) {
                    return Err(PdfError::Unsupported);
                }
                if let Err(error) = generate_page_content(handle.get(), library) {
                    apply(original);
                    let _ = generate_page_content(handle.get(), library);
                    return Err(error);
                }
            }
        }
        self.bump_generation();
        Ok(())
    }

    fn object_layers(
        &mut self,
        page: u32,
        index: u32,
        generation: u64,
        [width, height]: [i32; 2],
        cancel: &Cancellation,
    ) -> Result<ObjectLayers, PdfError> {
        let annotation = index & ObjectLayers::ANNOTATION_INDEX != 0;
        if !annotation {
            self.check_object_generation(generation)?;
        }
        if !(1..=raster::MAX_PDFIUM_WIDTH as i32).contains(&width)
            || !(1..=raster::MAX_HEIGHT as i32).contains(&height)
            || width as u64 * height as u64 > raster::MAX_PIXELS
        {
            return Err(PdfError::InvalidPage);
        }
        let page_handle = self.load_page(page, cancel)?;
        let page_raw = page_handle.get();
        let lib = &self.runtime.library;
        let get_annot = symbol!(
            lib,
            FPDFPage_GetAnnot,
            unsafe extern "system" fn(Handle, i32) -> Handle
        );
        let close_annot = symbol!(lib, FPDFPage_CloseAnnot, Close);
        let annotation_index = (index & !ObjectLayers::ANNOTATION_INDEX) as i32;
        let (raw, bounds) = if annotation {
            // SAFETY: PDFium bounds-checks the index on the live page.
            let annot = Resource::new(
                unsafe { get_annot(page_raw, annotation_index) },
                close_annot,
                || "Invalid annotation".into(),
            )?;
            let subtype = symbol!(
                lib,
                FPDFAnnot_GetSubtype,
                unsafe extern "system" fn(Handle) -> i32
            );
            let get_rect = symbol!(
                lib,
                FPDFAnnot_GetRect,
                unsafe extern "system" fn(Handle, *mut FsRectF) -> i32
            );
            let mut rect = FsRectF {
                left: 0.0,
                top: 0.0,
                right: 0.0,
                bottom: 0.0,
            };
            // SAFETY: annot is live and rect is a writable FS_RECTF.
            if !matches!(unsafe { subtype(annot.get()) }, 5 | 6 | 15)
                || unsafe { get_rect(annot.get(), &mut rect) } == 0
            {
                return Err(PdfError::Unsupported);
            }
            let (x0, y0) =
                page_to_display(page_raw, lib, f64::from(rect.left), f64::from(rect.top))?;
            let (x1, y1) =
                page_to_display(page_raw, lib, f64::from(rect.right), f64::from(rect.bottom))?;
            (
                std::ptr::null_mut(),
                crate::text::TextRect {
                    left: x0.min(x1).clamp(0.0, 1.0),
                    top: y0.min(y1).clamp(0.0, 1.0),
                    right: x0.max(x1).clamp(0.0, 1.0),
                    bottom: y0.max(y1).clamp(0.0, 1.0),
                },
            )
        } else {
            let raw = page_object(page_raw, index, lib)?;
            if !matches!(
                object_kind(raw, lib)?,
                PageObjectKind::Text | PageObjectKind::Image
            ) {
                return Err(PdfError::Unsupported);
            }
            (raw, object_bounds_normalized(page_raw, raw, lib)?)
        };
        if !bounds.is_valid() {
            return Err(PdfError::InvalidPage);
        }
        let [x, y, right, bottom] = ObjectLayers::crop(bounds, [width, height]);
        let (w, h) = (right - x, bottom - y);
        let length = ObjectLayers::byte_len(w, h).ok_or(PdfError::InvalidPage)?;
        let get = symbol!(
            lib,
            FPDFPageObj_GetIsActive,
            unsafe extern "system" fn(Handle, *mut i32) -> i32
        );
        let set = symbol!(
            lib,
            FPDFPageObj_SetIsActive,
            unsafe extern "system" fn(Handle, i32) -> i32
        );
        let count = symbol!(
            lib,
            FPDFPage_CountObjects,
            unsafe extern "system" fn(Handle) -> i32
        );
        let at = symbol!(
            lib,
            FPDFPage_GetObject,
            unsafe extern "system" fn(Handle, i32) -> Handle
        );
        let create = symbol!(
            lib,
            FPDFBitmap_CreateEx,
            unsafe extern "system" fn(i32, i32, i32, *mut u8, i32) -> Handle
        );
        let close = symbol!(lib, FPDFBitmap_Destroy, Close);
        let render = symbol!(
            lib,
            FPDF_RenderPageBitmap,
            unsafe extern "system" fn(Handle, Handle, i32, i32, i32, i32, i32, i32)
        );
        let render_crop = |background: bool| -> Result<Vec<u8>, PdfError> {
            cancel.check()?;
            let mut pixels = vec![if background { 255 } else { 0 }; length];
            // SAFETY: PDFium renders into the bounded crop and does not retain the buffer.
            unsafe {
                let bitmap =
                    Resource::new(create(w, h, 4, pixels.as_mut_ptr(), w * 4), close, || {
                        "Cannot allocate object bitmap".into()
                    })?;
                render(
                    bitmap.get(),
                    page_raw,
                    -x,
                    -y,
                    width,
                    height,
                    0,
                    i32::from(background || annotation),
                );
                if background {
                    self.draw_acroform(&page_handle, page, &bitmap, [-x, -y, width, height])?;
                }
            }
            Ok(pixels)
        };
        struct Restore {
            set: unsafe extern "system" fn(Handle, i32) -> i32,
            objects: Vec<(Handle, i32)>,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                for &(object, active) in self.objects.iter().rev() {
                    // SAFETY: the page owning these objects outlives this guard.
                    unsafe {
                        (self.set)(object, active);
                    }
                }
            }
        }
        let mut restore = Restore {
            set,
            objects: Vec::new(),
        };
        let get_flags = symbol!(
            lib,
            FPDFAnnot_GetFlags,
            unsafe extern "system" fn(Handle) -> i32
        );
        let set_flags = symbol!(
            lib,
            FPDFAnnot_SetFlags,
            unsafe extern "system" fn(Handle, i32) -> i32
        );
        struct RestoreFlags {
            set: unsafe extern "system" fn(Handle, i32) -> i32,
            items: Vec<(Resource, i32)>,
        }
        impl Drop for RestoreFlags {
            fn drop(&mut self) {
                for (annot, flags) in &self.items {
                    // SAFETY: the owning page outlives this guard.
                    unsafe {
                        (self.set)(annot.get(), *flags);
                    }
                }
            }
        }
        let hide = |slot, guard: &mut RestoreFlags| -> Result<(), PdfError> {
            // SAFETY: PDFium bounds-checks the index and the guard owns the annotation handle.
            let annot = Resource::new(unsafe { get_annot(page_raw, slot) }, close_annot, || {
                "Invalid annotation".into()
            })?;
            let flags = unsafe { get_flags(annot.get()) };
            if flags & 2 == 0 {
                if unsafe { set_flags(annot.get(), flags | 2) } == 0 {
                    return Err(PdfError::Unsupported);
                }
                guard.items.push((annot, flags));
            }
            Ok(())
        };
        let mut hidden = RestoreFlags {
            set: set_flags,
            items: Vec::new(),
        };
        // SAFETY: pointers refer to the live page; the guards restore temporary render state.
        let annot_count = symbol!(
            lib,
            FPDFPage_GetAnnotCount,
            unsafe extern "system" fn(Handle) -> i32
        );
        let (background, foreground) = unsafe {
            let background = if annotation {
                hide(annotation_index, &mut hidden)?;
                let background = render_crop(true)?;
                for (annot, flags) in &hidden.items {
                    if set_flags(annot.get(), *flags) == 0 {
                        return Err(PdfError::Unsupported);
                    }
                }
                hidden.items.clear();
                let num = annot_count(page_raw);
                for slot in 0..num {
                    cancel.check()?;
                    if slot != annotation_index {
                        hide(slot, &mut hidden)?;
                    }
                }
                background
            } else {
                let mut active = 0;
                if get(raw, &mut active) == 0 || active == 0 || set(raw, 0) == 0 {
                    return Err(PdfError::Unsupported);
                }
                restore.objects.push((raw, active));
                let background = render_crop(true)?;
                if set(raw, 1) == 0 {
                    return Err(PdfError::Unsupported);
                }
                background
            };
            for slot in 0..count(page_raw) {
                let object = at(page_raw, slot);
                let mut active = 0;
                if object.is_null() || get(object, &mut active) == 0 {
                    return Err(PdfError::Unsupported);
                }
                if object != raw && active != 0 {
                    if set(object, 0) == 0 {
                        return Err(PdfError::Unsupported);
                    }
                    restore.objects.push((object, active));
                }
            }
            (background, render_crop(false)?)
        };
        Ok(ObjectLayers {
            width: w,
            height: h,
            background,
            foreground,
        })
    }

    fn set_object_text(
        &mut self,
        page: u32,
        index: u32,
        generation: u64,
        text: &str,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        self.ensure_editable()?;
        self.check_object_generation(generation)?;
        let clean: String = text
            .chars()
            .filter(|ch| *ch != '\0')
            .take(MAX_OBJECT_TEXT_CHARS)
            .collect();
        if page >= self.count {
            return Err(PdfError::InvalidPage);
        }
        if clean.trim().is_empty()
            || clean.contains(['\r', '\n'])
            || clean
                .chars()
                .any(|ch| (ch as u32) < 0x20 || (0x7f..=0x9f).contains(&(ch as u32)))
        {
            return Err(PdfError::InvalidDocument(
                "Replacement text must be non-empty, single-line and printable".into(),
            ));
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let raw = page_object(handle.get(), index, library)?;
        if object_kind(raw, library)? != PageObjectKind::Text {
            return Err(PdfError::Unsupported);
        }
        let get_font = symbol!(
            library,
            FPDFTextObj_GetFont,
            unsafe extern "system" fn(Handle) -> Handle
        );
        let get_glyph_width = symbol!(
            library,
            FPDFFont_GetGlyphWidth,
            unsafe extern "system" fn(Handle, u32, f32, *mut f32) -> i32
        );
        // SAFETY: raw is a text object; the font is borrowed from it.
        let font = unsafe { get_font(raw) };
        if font.is_null() {
            return Err(PdfError::Unsupported);
        }
        for ch in clean.chars() {
            if ch == ' ' || ch == '\t' {
                continue;
            }
            let mut width = 0.0f32;
            // SAFETY: font is live, codepoint is a scalar value and width is valid.
            let ok = unsafe { get_glyph_width(font, ch as u32, 12.0, &mut width) };
            if ok == 0 || !width.is_finite() || width <= 0.0 {
                return Err(PdfError::Unsupported);
            }
        }
        let old_text = read_text_object(raw, handle.get(), library)?;
        if old_text.chars().count() > MAX_OBJECT_TEXT_CHARS {
            return Err(PdfError::Unsupported);
        }
        let set_text = symbol!(
            library,
            FPDFText_SetText,
            unsafe extern "system" fn(Handle, *const u16) -> i32
        );
        let mut utf16: Vec<u16> = clean.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: raw is live and utf16 is NUL-terminated UTF-16.
        if unsafe { set_text(raw, utf16.as_mut_ptr()) } == 0 {
            return Err(PdfError::Unsupported);
        }
        generate_page_content(handle.get(), library)?;
        let actual = read_text_object(raw, handle.get(), library)?;
        if actual != clean {
            if !old_text.is_empty() {
                let mut old_utf16: Vec<u16> =
                    old_text.encode_utf16().chain(std::iter::once(0)).collect();
                // SAFETY: raw is still live; restore the previous text.
                let _ = unsafe { set_text(raw, old_utf16.as_mut_ptr()) };
                let _ = generate_page_content(handle.get(), library);
            }
            return Err(PdfError::Unsupported);
        }
        self.bump_generation();
        cancel.check()?;
        Ok(())
    }

    fn remove_annotation(
        &mut self,
        page: u32,
        index: u32,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        if !self.annotate {
            return Err(PdfError::Access(
                "The document permissions do not allow annotations".into(),
            ));
        }
        if page >= self.count {
            return Err(PdfError::InvalidPage);
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        let remove = symbol!(
            library,
            FPDFPage_RemoveAnnot,
            unsafe extern "system" fn(Handle, i32) -> i32
        );
        // SAFETY: live page and validated annotation index.
        if unsafe { remove(handle.get(), index as i32) } == 0 {
            return Err(PdfError::InvalidPage);
        }
        cancel.check()?;
        Ok(())
    }

    fn page_count(&self) -> Option<u32> {
        Some(self.count)
    }

    fn metadata(&mut self, cancel: &Cancellation) -> Result<Metadata, PdfError> {
        cancel.check()?;
        let result = Metadata {
            title: self.read_metadata(c"Title")?,
            author: self.read_metadata(c"Author")?,
        };
        cancel.check()?;
        Ok(result)
    }

    fn page_dimensions(
        &mut self,
        page: u32,
        cancel: &Cancellation,
    ) -> Result<PageDimensions, PdfError> {
        self.dimensions(&self.load_page(page, cancel)?)
    }

    fn render(&mut self, page: u32, cancel: &Cancellation) -> Result<Frame, PdfError> {
        self.render_at_width(page, 1400, cancel)
    }

    fn extract_text(&mut self, index: u32, cancel: &Cancellation) -> Result<String, PdfError> {
        self.text_page(index, cancel).map(|text| text.text())
    }

    fn text_page(&mut self, index: u32, cancel: &Cancellation) -> Result<TextPage, PdfError> {
        if !self.copy {
            return Err(PdfError::Unsupported);
        }
        let page = self.load_page(index, cancel)?;
        let size = self.dimensions(&page)?;
        let open = symbol!(
            self.runtime.library,
            FPDFText_LoadPage,
            unsafe extern "system" fn(Handle) -> Handle
        );
        let close = symbol!(self.runtime.library, FPDFText_ClosePage, Close);
        let count = symbol!(
            self.runtime.library,
            FPDFText_CountChars,
            unsafe extern "system" fn(Handle) -> i32
        );
        let unicode = symbol!(
            self.runtime.library,
            FPDFText_GetUnicode,
            unsafe extern "system" fn(Handle, i32) -> u32
        );
        let char_box = symbol!(
            self.runtime.library,
            FPDFText_GetCharBox,
            unsafe extern "system" fn(Handle, i32, *mut f64, *mut f64, *mut f64, *mut f64) -> i32
        );
        let to_device = symbol!(
            self.runtime.library,
            FPDF_PageToDevice,
            unsafe extern "system" fn(
                Handle,
                i32,
                i32,
                i32,
                i32,
                i32,
                f64,
                f64,
                *mut i32,
                *mut i32,
            ) -> i32
        );
        let max_dimension = size.width_points.max(size.height_points);
        if !max_dimension.is_finite() || max_dimension > 1_000_000.0 {
            return Err("PDF page exceeds supported text coordinate bounds".into());
        }
        let scale = (1_000_000.0 / max_dimension).min(64.0);
        let device_width = (size.width_points * scale).round().clamp(1.0, 1_000_000.0) as i32;
        let device_height = (size.height_points * scale).round().clamp(1.0, 1_000_000.0) as i32;
        let map = |px: f64, py: f64| -> (f64, f64) {
            let mut dx = 0i32;
            let mut dy = 0i32;
            // SAFETY: the live page and text page belong to this worker, and
            // device dimensions are positive bounded integers.
            unsafe {
                to_device(
                    page.get(),
                    0,
                    0,
                    device_width,
                    device_height,
                    0,
                    px,
                    py,
                    &mut dx,
                    &mut dy,
                );
            }
            (
                f64::from(dx) / f64::from(device_width),
                f64::from(dy) / f64::from(device_height),
            )
        };
        // SAFETY: the text page is created from a live page and closed before
        // the page drops. No PDFium handle crosses a thread boundary.
        let tp =
            unsafe { Resource::new(open(page.get()), close, || "Cannot load PDF text".into())? };
        let raw_count = unsafe { count(tp.get()) };
        if !(0..=MAX_CHARS_PER_PAGE as i32).contains(&raw_count) {
            return Err("PDF page text exceeds supported bounds".into());
        }
        let raw_count = raw_count as usize;
        let mut chars = Vec::with_capacity(raw_count.min(16_384));
        for position in 0..raw_count {
            if position % 256 == 0 {
                cancel.check()?;
            }
            let code = unsafe { unicode(tp.get(), position as i32) };
            let code = if code > 0x10FFFF { 0xFFFD } else { code };
            let mut left = 0.0;
            let mut right = 0.0;
            let mut bottom = 0.0;
            let mut top = 0.0;
            // SAFETY: `position` is within the count reported for this text page.
            let has_box = unsafe {
                char_box(
                    tp.get(),
                    position as i32,
                    &mut left,
                    &mut right,
                    &mut bottom,
                    &mut top,
                )
            } != 0
                && [left, right, bottom, top]
                    .iter()
                    .all(|value| value.is_finite());
            let rect = if has_box {
                let corners = [(left, bottom), (left, top), (right, bottom), (right, top)];
                let mut min_x = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                for (px, py) in corners {
                    let (x, y) = map(px, py);
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
                let rect = TextRect {
                    left: min_x.clamp(0.0, 1.0),
                    top: min_y.clamp(0.0, 1.0),
                    right: max_x.clamp(0.0, 1.0),
                    bottom: max_y.clamp(0.0, 1.0),
                };
                rect.is_valid().then_some(rect)
            } else {
                None
            };
            chars.push(TextChar {
                unicode: code,
                rect,
            });
        }
        let text = TextPage {
            page: index,
            width_points: size.width_points,
            height_points: size.height_points,
            chars,
        };
        text.validate().map_err(PdfError::from)?;
        cancel.check()?;
        Ok(text)
    }

    fn render_at_width(
        &mut self,
        page: u32,
        width: u32,
        cancel: &Cancellation,
    ) -> Result<Frame, PdfError> {
        NativeDocument::render_at_width(self, page, width, cancel)
    }

    fn render_for_export(
        &mut self,
        page: u32,
        dpi: u32,
        cancel: &Cancellation,
    ) -> Result<Frame, PdfError> {
        NativeDocument::render_for_export_dpi(self, page, dpi, cancel)
    }

    fn editable(&self) -> bool {
        self.editable
    }

    fn move_pages(
        &mut self,
        page_indices: &[u32],
        dest_page_index: u32,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        self.ensure_editable()?;
        let indices = self.validated_indices(page_indices)?;
        let moved = u32::try_from(indices.len()).map_err(|_| PdfError::InvalidPage)?;
        // PDFium requires the destination to be a valid slot in the document
        // after removing the moved pages: 0..=count - moved.
        if dest_page_index > self.count - moved {
            return Err(PdfError::InvalidPage);
        }
        let dest = i32::try_from(dest_page_index).map_err(|_| PdfError::InvalidPage)?;
        let library = &self.runtime.library;
        // FPDF_MovePages(FPDF_DOCUMENT, const int*, unsigned long, int) -> FPDF_BOOL
        let move_pages = symbol!(
            library,
            FPDF_MovePages,
            unsafe extern "system" fn(Handle, *const i32, std::ffi::c_ulong, i32) -> i32
        );
        // SAFETY: document handle is live; indices owns `indices.len()` i32
        // values; the ABI matches fpdf_edit.h for this DLL.
        let ok = unsafe {
            move_pages(
                self.handle.get(),
                indices.as_ptr(),
                indices.len() as std::ffi::c_ulong,
                dest,
            )
        };
        if ok == 0 {
            return Err(PdfError::Backend(format!(
                "PDFium could not move pages (error {})",
                self.last_error()
            )));
        }
        self.refresh_count()?;
        cancel.check()?;
        Ok(())
    }

    fn delete_pages(
        &mut self,
        page_indices: &[u32],
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        self.ensure_editable()?;
        let mut indices = self.validated_indices(page_indices)?;
        if indices.len() >= self.count as usize {
            return Err(PdfError::InvalidDocument(
                "A PDF must keep at least one page".into(),
            ));
        }
        indices.sort_unstable_by(|a, b| b.cmp(a));
        let library = &self.runtime.library;
        // FPDFPage_Delete(FPDF_DOCUMENT, int) has no return value; indices were
        // validated above and are removed from the highest position first so
        // the remaining indices stay valid.
        let delete = symbol!(
            library,
            FPDFPage_Delete,
            unsafe extern "system" fn(Handle, i32)
        );
        for index in indices {
            // SAFETY: document handle is live and index is in range.
            unsafe { delete(self.handle.get(), index) };
            cancel.check()?;
        }
        self.refresh_count()?;
        Ok(())
    }

    fn page_rotation(&mut self, page: u32, cancel: &Cancellation) -> Result<u8, PdfError> {
        cancel.check()?;
        let handle = self.load_page(page, cancel)?;
        let get = symbol!(
            self.runtime.library,
            FPDFPage_GetRotation,
            unsafe extern "system" fn(Handle) -> i32
        );
        // SAFETY: the page was loaded from the live document.
        let rotation = unsafe { get(handle.get()) };
        match rotation {
            0..=3 => Ok(rotation as u8),
            _ => Err(PdfError::Backend(
                "PDFium returned an invalid page rotation".into(),
            )),
        }
    }

    fn set_page_rotation(
        &mut self,
        page: u32,
        quarter_turns: u8,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        self.ensure_editable()?;
        if quarter_turns > 3 || page >= self.count {
            return Err(PdfError::InvalidPage);
        }
        let handle = self.load_page(page, cancel)?;
        let library = &self.runtime.library;
        // FPDFPage_SetRotation(FPDF_PAGE, int) -> void; 0..3 clockwise
        // quarter turns as documented in fpdf_edit.h.
        let rotate = symbol!(
            library,
            FPDFPage_SetRotation,
            unsafe extern "system" fn(Handle, i32)
        );
        // SAFETY: the page was loaded from the live document and is closed
        // before the document is mutated further.
        unsafe { rotate(handle.get(), i32::from(quarter_turns)) };
        cancel.check()?;
        Ok(())
    }

    fn insert_blank_page(&mut self, index: u32, cancel: &Cancellation) -> Result<(), PdfError> {
        cancel.check()?;
        self.ensure_editable()?;
        if index > self.count {
            return Err(PdfError::InvalidPage);
        }
        let reference = if index == 0 { 0 } else { index - 1 };
        let reference_page = self.load_page(reference, cancel)?;
        let size = self.dimensions(&reference_page)?;
        drop(reference_page);
        let library = &self.runtime.library;
        // FPDFPage_New(FPDF_DOCUMENT, int, double, double) -> FPDF_PAGE
        let new_page = symbol!(
            library,
            FPDFPage_New,
            unsafe extern "system" fn(Handle, i32, f64, f64) -> Handle
        );
        let close = symbol!(library, FPDF_ClosePage, Close);
        // SAFETY: document handle is live and the page index is in 0..=count.
        let raw = unsafe {
            new_page(
                self.handle.get(),
                i32::try_from(index).map_err(|_| PdfError::InvalidPage)?,
                size.width_points,
                size.height_points,
            )
        };
        if raw.is_null() {
            return Err(PdfError::Backend(format!(
                "PDFium could not insert a blank page (error {})",
                self.last_error()
            )));
        }
        let page = Resource::new(raw, close, || "PDFium blank page unavailable".into())?;
        let generate = symbol!(
            library,
            FPDFPage_GenerateContent,
            unsafe extern "system" fn(Handle) -> i32
        );
        // SAFETY: the new page handle is live. A blank page has no objects yet,
        // so generation only writes an empty content stream.
        let ok = unsafe { generate(page.get()) };
        if ok == 0 {
            return Err(PdfError::Backend(format!(
                "PDFium could not generate the blank page (error {})",
                self.last_error()
            )));
        }
        drop(page);
        self.refresh_count()?;
        cancel.check()?;
        Ok(())
    }

    fn duplicate_page(
        &mut self,
        page: u32,
        dest_index: u32,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        self.ensure_editable()?;
        if page >= self.count || dest_index > self.count {
            return Err(PdfError::InvalidPage);
        }
        let library = &self.runtime.library;
        // FPDF_ImportPagesByIndex(FPDF_DOCUMENT dest, FPDF_DOCUMENT src,
        // const int* indices, unsigned long length, int index) -> FPDF_BOOL.
        // PDFium copies page objects, so importing from the same document
        // duplicates the page without re-rasterizing it.
        let import = symbol!(
            library,
            FPDF_ImportPagesByIndex,
            unsafe extern "system" fn(Handle, Handle, *const i32, std::ffi::c_ulong, i32) -> i32
        );
        let source = [i32::try_from(page).map_err(|_| PdfError::InvalidPage)?];
        let dest = i32::try_from(dest_index).map_err(|_| PdfError::InvalidPage)?;
        // SAFETY: both document handles are the same live document; the
        // source index is validated and the destination is in 0..=count.
        let ok = unsafe {
            import(
                self.handle.get(),
                self.handle.get(),
                source.as_ptr(),
                1 as std::ffi::c_ulong,
                dest,
            )
        };
        if ok == 0 {
            return Err(PdfError::Backend(format!(
                "PDFium could not duplicate the page (error {})",
                self.last_error()
            )));
        }
        self.refresh_count()?;
        cancel.check()?;
        Ok(())
    }

    fn import_pages(
        &mut self,
        source: &Path,
        range: Option<&str>,
        indices: Option<&[u32]>,
        dest_index: u32,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        let source = PathBuf::from(source);
        if source.as_os_str().to_string_lossy().starts_with(r"\\") {
            return Err("Expected a local PDF".into());
        }
        let file = std::fs::File::open(&source)
            .map_err(|error| PdfError::Access(format!("Cannot open source PDF: {error}")))?;
        self.import_read_file(file, range, indices, dest_index, cancel)
    }

    fn extract_pages(
        &mut self,
        indices: &[u32],
        writer: &mut dyn std::io::Write,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        cancel.check()?;
        self.ensure_editable()?;
        if indices.is_empty() || indices.len() > 10_000 {
            return Err(PdfError::InvalidPage);
        }
        let selected = self.validated_indices(indices)?;
        let library = &self.runtime.library;
        let create = symbol!(
            library,
            FPDF_CreateNewDocument,
            unsafe extern "system" fn() -> Handle
        );
        let close = symbol!(library, FPDF_CloseDocument, Close);
        let import = symbol!(
            library,
            FPDF_ImportPagesByIndex,
            unsafe extern "system" fn(Handle, Handle, *const i32, std::ffi::c_ulong, i32) -> i32
        );
        let save = symbol!(
            library,
            FPDF_SaveAsCopy,
            unsafe extern "system" fn(Handle, *mut FileWrite, c_ulong) -> i32
        );
        // SAFETY: creates an empty document owned by PDFium.
        let raw = unsafe { create() };
        if raw.is_null() {
            return Err(PdfError::Backend(
                "PDFium could not create the extracted document".into(),
            ));
        }
        let extracted = Resource::new(raw, close, || "Extracted PDF unavailable".into())?;
        cancel.check()?;
        // SAFETY: both handles are live; indices are validated and belong to
        // the source document; destination 0 appends in order.
        let ok = unsafe {
            import(
                extracted.get(),
                self.handle.get(),
                selected.as_ptr(),
                selected.len() as std::ffi::c_ulong,
                0,
            )
        };
        if ok == 0 {
            return Err(PdfError::Backend(format!(
                "PDFium could not extract pages (error {})",
                self.last_error()
            )));
        }
        cancel.check()?;
        let mut target = CopyWriter {
            interface: FileWrite {
                version: 1,
                write_block: write_copy_block,
            },
            writer,
            error: None,
        };
        // SAFETY: extracted document is live and FPDF_FILEWRITE is the first
        // field of CopyWriter, which the callback casts back synchronously.
        let ok = unsafe { save(extracted.get(), &mut target.interface, 0) };
        if let Some(error) = target.error {
            return Err(PdfError::Access(format!(
                "Cannot write the extracted PDF: {error}"
            )));
        }
        if ok == 0 {
            return Err(PdfError::Backend(format!(
                "PDFium could not save the extracted PDF (error {})",
                self.last_error()
            )));
        }
        cancel.check()?;
        Ok(())
    }

    fn save_as_copy(
        &mut self,
        writer: &mut dyn std::io::Write,
        cancel: &Cancellation,
    ) -> Result<(), PdfError> {
        if self.unlocked {
            return Err(PdfError::Unsupported);
        }
        cancel.check()?;
        let library = &self.runtime.library;
        // FPDF_SaveAsCopy(FPDF_DOCUMENT, FPDF_FILEWRITE*, FPDF_DWORD) -> FPDF_BOOL
        let save = symbol!(
            library,
            FPDF_SaveAsCopy,
            unsafe extern "system" fn(Handle, *mut FileWrite, c_ulong) -> i32
        );
        let mut target = CopyWriter {
            interface: FileWrite {
                version: 1,
                write_block: write_copy_block,
            },
            writer,
            error: None,
        };
        // SAFETY: the document handle is live and FPDF_FILEWRITE is the first
        // field of CopyWriter, which the callback casts back. PDFium calls the
        // callback synchronously during this call.
        let ok = unsafe { save(self.handle.get(), &mut target.interface, 0) };
        if let Some(error) = target.error {
            return Err(PdfError::Access(format!(
                "Cannot write the PDF copy: {error}"
            )));
        }
        if ok == 0 {
            return Err(PdfError::Backend(format!(
                "PDFium could not save the document (error {})",
                self.last_error()
            )));
        }
        cancel.check()?;
        Ok(())
    }
}

fn form_option_string(
    get_string: unsafe extern "system" fn(Handle, Handle, i32, *mut u16, c_ulong) -> c_ulong,
    form: Handle,
    annot: Handle,
    option: i32,
) -> Option<String> {
    // SAFETY: live handles; null buffer asks for the UTF-16 byte length.
    let required = unsafe { get_string(form, annot, option, std::ptr::null_mut(), 0) };
    if required == 0 || required > 4096 {
        return None;
    }
    let mut buffer = vec![0u16; (required as usize).div_ceil(2) + 1];
    // SAFETY: buffer capacity matches the reported byte length.
    let written = unsafe { get_string(form, annot, option, buffer.as_mut_ptr(), required) };
    if written == 0 {
        return None;
    }
    let len = (written as usize / 2).min(buffer.len());
    let mut value = String::from_utf16_lossy(&buffer[..len]);
    while value.ends_with('\0') {
        value.pop();
    }
    Some(value)
}

fn form_string(
    get_string: unsafe extern "system" fn(Handle, Handle, *mut u16, c_ulong) -> c_ulong,
    form: Handle,
    annot: Handle,
) -> Option<String> {
    // SAFETY: live form and annotation handles; null buffer asks for length.
    let required = unsafe { get_string(form, annot, std::ptr::null_mut(), 0) };
    if required == 0 || required > 64 * 1024 {
        return None;
    }
    let mut buffer = vec![0u16; (required as usize).div_ceil(2) + 1];
    // SAFETY: buffer capacity matches bytes reported by PDFium.
    let written = unsafe { get_string(form, annot, buffer.as_mut_ptr(), required) };
    if written == 0 {
        return None;
    }
    let len = (written as usize / 2).min(buffer.len());
    let mut value = String::from_utf16_lossy(&buffer[..len]);
    while value.ends_with('\0') {
        value.pop();
    }
    Some(value)
}

fn annot_string(
    get_string: unsafe extern "system" fn(Handle, *const c_char, *mut u16, c_ulong) -> c_ulong,
    annot: Handle,
    key: &std::ffi::CStr,
) -> Option<String> {
    // SAFETY: live annotation; null buffer returns the required byte length.
    let required = unsafe { get_string(annot, key.as_ptr(), std::ptr::null_mut(), 0) };
    if required == 0 || required > 64 * 1024 {
        return None;
    }
    let mut buffer = vec![0u16; (required as usize).div_ceil(2) + 1];
    // SAFETY: buffer has at least `required` bytes.
    let written = unsafe {
        get_string(
            annot,
            key.as_ptr(),
            buffer.as_mut_ptr(),
            (buffer.len() * 2) as c_ulong,
        )
    };
    let take = (written as usize / 2).min(buffer.len());
    let end = buffer[..take]
        .iter()
        .position(|unit| *unit == 0)
        .unwrap_or(take);
    Some(String::from_utf16_lossy(&buffer[..end]))
}

fn set_annot_string(
    set_string: unsafe extern "system" fn(Handle, *const c_char, *const u16) -> i32,
    annot: Handle,
    key: &std::ffi::CStr,
    text: &str,
) -> bool {
    let mut units: Vec<u16> = text.encode_utf16().collect();
    units.push(0);
    // SAFETY: live annotation, NUL-terminated key and UTF-16 buffer.
    unsafe { set_string(annot, key.as_ptr(), units.as_ptr()) != 0 }
}

/// Updates the border width of an annotation.
///
/// `FPDFAnnot_SetBorder` only writes `/Border`. When the annotation already
/// has `/BS` (external writers), `/BS` keeps the old width and takes
/// precedence in viewers and in PDFium's own appearance generator. Ink
/// annotations are rebuilt so `/Border` is the only width source. Other
/// subtypes or oversized ink lists fall back to `FPDFAnnot_SetBorder`.
const OBJECT_DEVICE: i32 = 1_000_000;

fn display_to_page(
    page: Handle,
    library: &Library,
    nx: f64,
    ny: f64,
) -> Result<(f64, f64), PdfError> {
    let to_page = symbol!(
        library,
        FPDF_DeviceToPage,
        unsafe extern "system" fn(
            Handle,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            *mut f64,
            *mut f64,
        ) -> i32
    );
    let dx = (nx.clamp(0.0, 1.0) * f64::from(OBJECT_DEVICE)).round() as i32;
    let dy = (ny.clamp(0.0, 1.0) * f64::from(OBJECT_DEVICE)).round() as i32;
    let (mut px, mut py) = (0.0, 0.0);
    // SAFETY: page is live and device coordinates are bounded.
    let ok = unsafe {
        to_page(
            page,
            0,
            0,
            OBJECT_DEVICE,
            OBJECT_DEVICE,
            0,
            dx,
            dy,
            &mut px,
            &mut py,
        )
    };
    if ok == 0 || !px.is_finite() || !py.is_finite() {
        return Err(PdfError::Backend(
            "PDFium could not map object coordinates".into(),
        ));
    }
    Ok((px, py))
}

fn page_to_display(
    page: Handle,
    library: &Library,
    x: f64,
    y: f64,
) -> Result<(f64, f64), PdfError> {
    let to_device = symbol!(
        library,
        FPDF_PageToDevice,
        unsafe extern "system" fn(
            Handle,
            i32,
            i32,
            i32,
            i32,
            i32,
            f64,
            f64,
            *mut i32,
            *mut i32,
        ) -> i32
    );
    let (mut dx, mut dy) = (0i32, 0i32);
    // SAFETY: page is live; output pointers are valid.
    let ok = unsafe {
        to_device(
            page,
            0,
            0,
            OBJECT_DEVICE,
            OBJECT_DEVICE,
            0,
            x,
            y,
            &mut dx,
            &mut dy,
        )
    };
    if ok == 0 {
        return Err(PdfError::Backend(
            "PDFium could not map object bounds".into(),
        ));
    }
    Ok((
        f64::from(dx) / f64::from(OBJECT_DEVICE),
        f64::from(dy) / f64::from(OBJECT_DEVICE),
    ))
}

fn display_delta_to_page(
    page: Handle,
    library: &Library,
    dx: f64,
    dy: f64,
) -> Result<(f64, f64), PdfError> {
    let (x0, y0) = display_to_page(page, library, 0.5, 0.5)?;
    let (x1, y1) = display_to_page(page, library, 0.5 + dx / 4.0, 0.5 + dy / 4.0)?;
    Ok(((x1 - x0) * 4.0, (y1 - y0) * 4.0))
}

fn display_axes_in_page(page: Handle, library: &Library) -> Result<(f64, f64, f64, f64), PdfError> {
    let (x0, y0) = display_to_page(page, library, 0.5, 0.5)?;
    let (x1, y1) = display_to_page(page, library, 0.6, 0.5)?;
    let (x2, y2) = display_to_page(page, library, 0.5, 0.6)?;
    Ok((
        (x1 - x0) / 0.1,
        (y1 - y0) / 0.1,
        (x2 - x0) / 0.1,
        (y2 - y0) / 0.1,
    ))
}

fn page_object(page: Handle, index: u32, library: &Library) -> Result<Handle, PdfError> {
    let count = symbol!(
        library,
        FPDFPage_CountObjects,
        unsafe extern "system" fn(Handle) -> i32
    );
    // SAFETY: page is live.
    let total = unsafe { count(page) };
    if total < 0 || total as usize > MAX_PAGE_OBJECTS || index >= total as u32 {
        return Err(PdfError::InvalidPage);
    }
    let get_object = symbol!(
        library,
        FPDFPage_GetObject,
        unsafe extern "system" fn(Handle, i32) -> Handle
    );
    // SAFETY: index is in range; object is owned by page.
    let raw = unsafe { get_object(page, index as i32) };
    if raw.is_null() {
        return Err(PdfError::InvalidPage);
    }
    Ok(raw)
}

fn object_kind(raw: Handle, library: &Library) -> Result<PageObjectKind, PdfError> {
    let get_type = symbol!(
        library,
        FPDFPageObj_GetType,
        unsafe extern "system" fn(Handle) -> i32
    );
    // SAFETY: raw is a live page object.
    Ok(match unsafe { get_type(raw) } {
        1 => PageObjectKind::Text,
        2 => PageObjectKind::Path,
        3 => PageObjectKind::Image,
        4 => PageObjectKind::Shading,
        5 => PageObjectKind::Form,
        _ => PageObjectKind::Unknown,
    })
}

fn watermark_form_image(raw: Handle, library: &Library) -> Option<Handle> {
    fn child_image(raw: Handle, library: &Library) -> Result<Handle, PdfError> {
        if object_kind(raw, library)? != PageObjectKind::Form {
            return Err(PdfError::Unsupported);
        }
        let count = symbol!(
            library,
            FPDFFormObj_CountObjects,
            unsafe extern "system" fn(Handle) -> i32
        );
        let child = symbol!(
            library,
            FPDFFormObj_GetObject,
            unsafe extern "system" fn(Handle, std::ffi::c_ulong) -> Handle
        );
        // SAFETY: raw is a live form object. Children are borrowed from this form.
        let image = unsafe {
            if count(raw) == 1 {
                child(raw, 0)
            } else {
                null_mut()
            }
        };
        if image.is_null() || object_kind(image, library)? != PageObjectKind::Image {
            return Err(PdfError::Unsupported);
        }
        let m = object_matrix(image, library)?;
        if [(m.a - 1.0), m.b, m.c, (m.d - 1.0), m.e, m.f]
            .iter()
            .any(|v| v.abs() > 1e-4)
        {
            return Err(PdfError::Unsupported);
        }
        Ok(image)
    }
    child_image(raw, library).ok()
}

fn object_can_move(raw: Handle, library: &Library) -> Result<bool, PdfError> {
    Ok(matches!(
        object_kind(raw, library)?,
        PageObjectKind::Text | PageObjectKind::Image
    ) || watermark_form_image(raw, library).is_some())
}

fn object_matrix(raw: Handle, library: &Library) -> Result<FsMatrix, PdfError> {
    let get_matrix = symbol!(
        library,
        FPDFPageObj_GetMatrix,
        unsafe extern "system" fn(Handle, *mut FsMatrix) -> i32
    );
    let mut matrix = FsMatrix {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };
    // SAFETY: raw is live and matrix is complete.
    if unsafe { get_matrix(raw, &mut matrix) } == 0
        || ![matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f]
            .iter()
            .all(|value| value.is_finite())
    {
        return Err(PdfError::Backend(
            "PDFium returned an invalid object matrix".into(),
        ));
    }
    Ok(matrix)
}

fn object_bounds_normalized(
    page: Handle,
    raw: Handle,
    library: &Library,
) -> Result<TextRect, PdfError> {
    let get_bounds = symbol!(
        library,
        FPDFPageObj_GetBounds,
        unsafe extern "system" fn(Handle, *mut f32, *mut f32, *mut f32, *mut f32) -> i32
    );
    let (mut left, mut bottom, mut right, mut top) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    // SAFETY: raw is live and output pointers are valid.
    if unsafe { get_bounds(raw, &mut left, &mut bottom, &mut right, &mut top) } == 0
        || ![left, bottom, right, top]
            .iter()
            .all(|value| value.is_finite())
        || right < left
        || top < bottom
    {
        return Err(PdfError::Backend("Page object has invalid bounds".into()));
    }
    let corners = [
        (f64::from(left), f64::from(bottom)),
        (f64::from(left), f64::from(top)),
        (f64::from(right), f64::from(bottom)),
        (f64::from(right), f64::from(top)),
    ];
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for (x, y) in corners {
        let (nx, ny) = page_to_display(page, library, x, y)?;
        min_x = min_x.min(nx);
        min_y = min_y.min(ny);
        max_x = max_x.max(nx);
        max_y = max_y.max(ny);
    }
    let clamp = |value: f64| -> f64 {
        if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let (mut l, mut t, mut r, mut b) = (clamp(min_x), clamp(min_y), clamp(max_x), clamp(max_y));
    if r - l < 1e-5 {
        r = (l + 1e-5).min(1.0);
        l = (r - 1e-5).max(0.0);
    }
    if b - t < 1e-5 {
        b = (t + 1e-5).min(1.0);
        t = (b - 1e-5).max(0.0);
    }
    Ok(TextRect {
        left: l,
        top: t,
        right: r,
        bottom: b,
    })
}

fn object_fill(raw: Handle, library: &Library) -> Option<AnnotationColor> {
    fn fill(raw: Handle, library: &Library) -> Result<AnnotationColor, PdfError> {
        let get = symbol!(
            library,
            FPDFPageObj_GetFillColor,
            unsafe extern "system" fn(Handle, *mut u32, *mut u32, *mut u32, *mut u32) -> i32
        );
        let (mut red, mut green, mut blue, mut alpha) = (0, 0, 0, 0);
        // SAFETY: raw is live and all four outputs are writable.
        if unsafe { get(raw, &mut red, &mut green, &mut blue, &mut alpha) } == 0 {
            return Err(PdfError::Unsupported);
        }
        Ok(AnnotationColor {
            red: red as u8,
            green: green as u8,
            blue: blue as u8,
            alpha: alpha as u8,
        })
    }
    fill(raw, library).ok()
}

fn style_size_available(library: &Library) -> bool {
    !library.symbol(c"FPDFTextObj_SetFontSize").is_null()
}

fn text_style_capabilities(raw: Handle, library: &Library, text: Option<&str>) -> u8 {
    let has = |name: &std::ffi::CStr| !library.symbol(name).is_null();
    let mut flags = if style_size_available(library) {
        TextStyleEdit::SIZE
    } else {
        0
    };
    let fill_only = (|| -> Result<bool, PdfError> {
        let mode = symbol!(
            library,
            FPDFTextObj_GetTextRenderMode,
            unsafe extern "system" fn(Handle) -> i32
        );
        // SAFETY: raw is a live text object.
        Ok(unsafe { mode(raw) } == 0)
    })()
    .unwrap_or(false);
    if fill_only && object_fill(raw, library).is_some() && has(c"FPDFPageObj_SetFillColor") {
        flags |= TextStyleEdit::COLOR;
    }
    let simple = || -> Result<bool, PdfError> {
        let marks = symbol!(
            library,
            FPDFPageObj_CountMarks,
            unsafe extern "system" fn(Handle) -> i32
        );
        let clip = symbol!(
            library,
            FPDFPageObj_GetClipPath,
            unsafe extern "system" fn(Handle) -> Handle
        );
        let paths = symbol!(
            library,
            FPDFClipPath_CountPaths,
            unsafe extern "system" fn(Handle) -> i32
        );
        let transparent = symbol!(
            library,
            FPDFPageObj_HasTransparency,
            unsafe extern "system" fn(Handle) -> i32
        );
        // SAFETY: clip, if present, is borrowed from the live object.
        let clip = unsafe { clip(raw) };
        // PDFium returns a wrapper for an absent clip and CountPaths returns -1
        // for that wrapper. A positive count represents actual clipping paths.
        Ok(unsafe {
            marks(raw) == 0 && transparent(raw) == 0 && (clip.is_null() || paths(clip) <= 0)
        })
    };
    if fill_only
        && flags & TextStyleEdit::COLOR != 0
        && text.is_some_and(|text| {
            !text.is_empty()
                && text.chars().count() <= MAX_OBJECT_TEXT_CHARS
                && text
                    .chars()
                    .all(|ch| matches!(ch, ' '..='~' | '\u{00a1}'..='\u{00ff}'))
        })
        && simple().unwrap_or(false)
        && has(c"FPDFPage_InsertObjectAtIndex")
    {
        flags |= TextStyleEdit::FONT;
    }
    flags
}

fn replace_text_font(
    document: Handle,
    page: Handle,
    library: &Library,
    old: Handle,
    index: u32,
    font: TextFont,
    text: &str,
) -> Result<(), PdfError> {
    let create = symbol!(
        library,
        FPDFPageObj_NewTextObj,
        unsafe extern "system" fn(Handle, *const c_char, f32) -> Handle
    );
    let get_font = symbol!(
        library,
        FPDFTextObj_GetFont,
        unsafe extern "system" fn(Handle) -> Handle
    );
    let font_name = symbol!(
        library,
        FPDFFont_GetBaseFontName,
        unsafe extern "system" fn(Handle, *mut c_char, usize) -> usize
    );
    let destroy = symbol!(library, FPDFPageObj_Destroy, Close);
    let size = symbol!(
        library,
        FPDFTextObj_GetFontSize,
        unsafe extern "system" fn(Handle, *mut f32) -> i32
    );
    let set_text = symbol!(
        library,
        FPDFText_SetText,
        unsafe extern "system" fn(Handle, *const u16) -> i32
    );
    let set_matrix = symbol!(
        library,
        FPDFPageObj_SetMatrix,
        unsafe extern "system" fn(Handle, *const FsMatrix) -> i32
    );
    let set_color = symbol!(
        library,
        FPDFPageObj_SetFillColor,
        unsafe extern "system" fn(Handle, u32, u32, u32, u32) -> i32
    );
    let insert = symbol!(
        library,
        FPDFPage_InsertObjectAtIndex,
        unsafe extern "system" fn(Handle, Handle, usize) -> i32
    );
    let remove = symbol!(
        library,
        FPDFPage_RemoveObject,
        unsafe extern "system" fn(Handle, Handle) -> i32
    );
    let matrix = object_matrix(old, library)?;
    let color = object_fill(old, library).ok_or(PdfError::Unsupported)?;
    let mut points = 0.0;
    let utf16: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: old and page are live. The new object's RAII ownership transfers only on insertion.
    unsafe {
        if size(old, &mut points) == 0 || !points.is_finite() || points <= 0.0 {
            return Err(PdfError::Unsupported);
        }
        let new = Resource::new(
            create(document, font.name().as_ptr(), points),
            destroy,
            || "Cannot create text with the selected font".into(),
        )?;
        let raw = new.get();
        let chosen = get_font(raw);
        let mut name = [0u8; 128];
        let length = if chosen.is_null() {
            0
        } else {
            font_name(chosen, name.as_mut_ptr().cast(), name.len())
        };
        if name.get(..length) != Some(font.name().to_bytes_with_nul()) {
            return Err(PdfError::Unsupported);
        }

        if set_text(raw, utf16.as_ptr()) == 0
            || set_matrix(raw, &matrix) == 0
            || set_color(
                raw,
                color.red.into(),
                color.green.into(),
                color.blue.into(),
                color.alpha.into(),
            ) == 0
        {
            return Err(PdfError::Unsupported);
        }
        // Inserting directly before the old object inherits its content stream.
        // InsertObjectAtIndex consumes its input even when insertion fails.
        std::mem::forget(new);
        if insert(page, raw, index as usize) == 0 {
            return Err(PdfError::Unsupported);
        }
        if remove(page, old) == 0 {
            if remove(page, raw) != 0 {
                destroy(raw);
            }
            return Err(PdfError::Unsupported);
        }
        let result = if read_text_object(raw, page, library).is_ok_and(|value| value == text) {
            generate_page_content(page, library)
        } else {
            Err(PdfError::Unsupported)
        };
        if let Err(error) = result {
            if remove(page, raw) != 0 {
                destroy(raw);
            }
            if insert(page, old, index as usize) != 0 {
                let _ = generate_page_content(page, library);
            }
            return Err(error);
        }
        destroy(old);
    }
    Ok(())
}

fn read_text_object(raw: Handle, page: Handle, library: &Library) -> Result<String, PdfError> {
    let load = symbol!(
        library,
        FPDFText_LoadPage,
        unsafe extern "system" fn(Handle) -> Handle
    );
    let close = symbol!(library, FPDFText_ClosePage, Close);
    // SAFETY: page is live; the text page is local to this call.
    let text_page = Resource::new(unsafe { load(page) }, close, || {
        "Cannot load page text for object editing".into()
    })?;
    let get_text = symbol!(
        library,
        FPDFTextObj_GetText,
        unsafe extern "system" fn(Handle, Handle, *mut u16, c_ulong) -> c_ulong
    );
    // SAFETY: raw and text_page are live; null query returns required bytes.
    let required = unsafe { get_text(raw, text_page.get(), null_mut(), 0) } as usize;
    if required <= 2 {
        return Ok(String::new());
    }
    // FPDFTextObj_GetText needs the full buffer. Read the complete object text
    // up to 1 MiB; larger objects are rejected as unsupported by the caller.
    if required > 1024 * 1024 {
        return Err(PdfError::Unsupported);
    }
    let mut buffer = vec![0u16; required.div_ceil(2)];
    // SAFETY: buffer has `required` bytes.
    let written = unsafe {
        get_text(
            raw,
            text_page.get(),
            buffer.as_mut_ptr(),
            (buffer.len() * 2) as c_ulong,
        )
    } as usize;
    let take = (written / 2).min(buffer.len());
    let decoded = String::from_utf16_lossy(&buffer[..take]);
    Ok(decoded.chars().filter(|ch| *ch != '\0').collect())
}

fn generate_page_content(page: Handle, library: &Library) -> Result<(), PdfError> {
    let generate = symbol!(
        library,
        FPDFPage_GenerateContent,
        unsafe extern "system" fn(Handle) -> i32
    );
    // SAFETY: page is live and all changes are complete.
    if unsafe { generate(page) } == 0 {
        return Err(PdfError::Backend(
            "PDFium could not regenerate the page content".into(),
        ));
    }
    Ok(())
}

fn set_appearance_stream(annot: Handle, library: &Library, content: &str) -> Result<(), PdfError> {
    let set_ap = symbol!(
        library,
        FPDFAnnot_SetAP,
        unsafe extern "system" fn(Handle, i32, *const u16) -> i32
    );
    let wide: Vec<u16> = content.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: annot is live; wide is NUL-terminated UTF-16 accepted by
    // FPDFAnnot_SetAP for the normal appearance mode (0).
    if unsafe { set_ap(annot, 0, wide.as_ptr()) } == 0 {
        return Err(PdfError::Backend(
            "PDFium could not set the annotation appearance".into(),
        ));
    }
    Ok(())
}

fn shape_appearance_content(
    subtype: i32,
    rect: &FsRectF,
    color: AnnotationColor,
    width: f32,
) -> String {
    let red = f32::from(color.red) / 255.0;
    let green = f32::from(color.green) / 255.0;
    let blue = f32::from(color.blue) / 255.0;
    let width = where_width(width);
    let x0 = rect.left;
    let y0 = rect.bottom;
    let x1 = rect.right;
    let y1 = rect.top;
    if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite())
        || x1 <= x0
        || y1 <= y0
    {
        return String::new();
    }
    // PDFium uses /Rect as the form /BBox. Keep the entire stroke inside it,
    // with sub-point clearance for rasterization and PDF coordinate rounding.
    let clearance = ((x1 - x0).min(y1 - y0) * 0.05).min(0.05);
    let width = width.min((x1 - x0).min(y1 - y0) - 4.0 * clearance);
    let inset = width / 2.0 + clearance;
    let (x0, y0, x1, y1) = (x0 + inset, y0 + inset, x1 - inset, y1 - inset);
    if subtype == 5 {
        return format!(
            "{red:.3} {green:.3} {blue:.3} RG {width:.3} w {x0:.3} {y0:.3} {:.3} {:.3} re S",
            x1 - x0,
            y1 - y0
        );
    }
    if subtype == 6 {
        let cx = (x0 + x1) / 2.0;
        let cy = (y0 + y1) / 2.0;
        let rx = (x1 - x0) / 2.0;
        let ry = (y1 - y0) / 2.0;
        let kx = rx * 0.552_284_8;
        let ky = ry * 0.552_284_8;
        return format!(
            "{red:.3} {green:.3} {blue:.3} RG {width:.3} w {x0:.3} {cy:.3} m \
             {x0:.3} {:.3} {:.3} {y1:.3} {cx:.3} {y1:.3} c \
             {:.3} {y1:.3} {x1:.3} {:.3} {x1:.3} {cy:.3} c \
             {x1:.3} {:.3} {:.3} {y0:.3} {cx:.3} {y0:.3} c \
             {:.3} {y0:.3} {x0:.3} {:.3} {x0:.3} {cy:.3} c S",
            cy + ky,
            cx - kx,
            cx + kx,
            cy + ky,
            cy - ky,
            cx + kx,
            cx - kx,
            cy - ky
        );
    }
    String::new()
}

fn where_width(width: f32) -> f32 {
    if width.is_finite() {
        width.clamp(0.25, 32.0)
    } else {
        1.0
    }
}

fn ink_appearance_content(paths: &[Vec<FsPointF>], color: AnnotationColor, width: f32) -> String {
    let red = f32::from(color.red) / 255.0;
    let green = f32::from(color.green) / 255.0;
    let blue = f32::from(color.blue) / 255.0;
    let width = where_width(width);
    let mut content = format!("{red:.3} {green:.3} {blue:.3} RG {width:.3} w 1 J 1 j ");
    let mut segments = 0usize;
    for path in paths {
        if let Some(first) = path.first() {
            content.push_str(&format!("{:.3} {:.3} m ", first.x, first.y));
            for point in &path[1..] {
                content.push_str(&format!("{:.3} {:.3} l ", point.x, point.y));
                segments += 1;
            }
        }
    }
    if segments == 0 {
        return String::new();
    }
    content.push('S');
    content
}

/// Rebuilds the normal appearance for the simple vector annotation kinds from
/// their stored PDF geometry, color and border width.
fn rebuild_appearance(annot: Handle, library: &Library) -> Result<(), PdfError> {
    let get_subtype = symbol!(
        library,
        FPDFAnnot_GetSubtype,
        unsafe extern "system" fn(Handle) -> i32
    );
    let subtype = unsafe { get_subtype(annot) };
    if !matches!(subtype, 5 | 6 | 15) {
        return Ok(());
    }
    let get_rect = symbol!(
        library,
        FPDFAnnot_GetRect,
        unsafe extern "system" fn(Handle, *mut FsRectF) -> i32
    );
    let mut rect = FsRectF {
        left: 0.0,
        top: 0.0,
        right: 0.0,
        bottom: 0.0,
    };
    // SAFETY: annot is live and rect is a complete FS_RECTF.
    if unsafe { get_rect(annot, &mut rect) } == 0 {
        return Ok(());
    }
    let get_color = symbol!(
        library,
        FPDFAnnot_GetColor,
        unsafe extern "system" fn(Handle, i32, *mut u32, *mut u32, *mut u32, *mut u32) -> i32
    );
    let (mut red, mut green, mut blue, mut alpha) = (0u32, 0u32, 0u32, 255u32);
    // SAFETY: annot is live; output pointers are valid.
    let color = if unsafe { get_color(annot, 0, &mut red, &mut green, &mut blue, &mut alpha) } != 0
    {
        AnnotationColor {
            red: red.min(255) as u8,
            green: green.min(255) as u8,
            blue: blue.min(255) as u8,
            alpha: alpha.min(255) as u8,
        }
    } else if let Some(color) = appearance_color(annot, library) {
        color
    } else {
        return Ok(());
    };
    let get_border = symbol!(
        library,
        FPDFAnnot_GetBorder,
        unsafe extern "system" fn(Handle, *mut f32, *mut f32, *mut f32) -> i32
    );
    let (mut horizontal, mut vertical, mut border_width) = (0.0f32, 0.0f32, 0.0f32);
    let width = if unsafe { get_border(annot, &mut horizontal, &mut vertical, &mut border_width) }
        != 0
        && border_width.is_finite()
        && border_width > 0.0
    {
        border_width
    } else {
        1.0
    };
    let content = if subtype == 15 {
        let ink_count = symbol!(
            library,
            FPDFAnnot_GetInkListCount,
            unsafe extern "system" fn(Handle) -> c_ulong
        );
        let ink_path = symbol!(
            library,
            FPDFAnnot_GetInkListPath,
            unsafe extern "system" fn(Handle, c_ulong, *mut FsPointF, c_ulong) -> c_ulong
        );
        let count = unsafe { ink_count(annot) };
        if count == 0 || count > 64 {
            return Ok(());
        }
        let mut paths = Vec::with_capacity(count as usize);
        let mut total = 0usize;
        for path_index in 0..count {
            // SAFETY: annot is live and path_index is in range; null returns size.
            let points = unsafe { ink_path(annot, path_index, std::ptr::null_mut(), 0) } as usize;
            if points == 0 || total + points > 2048 {
                return Ok(());
            }
            let mut buffer = vec![FsPointF { x: 0.0, y: 0.0 }; points];
            // SAFETY: buffer has room for `points` FS_POINTF values.
            let written =
                unsafe { ink_path(annot, path_index, buffer.as_mut_ptr(), points as c_ulong) }
                    as usize;
            if written == 0 {
                return Ok(());
            }
            buffer.truncate(written.min(points));
            total += buffer.len();
            paths.push(buffer);
        }
        let pad = where_width(width) / 2.0 + 1.0;
        let mut extents = FsRectF {
            left: f32::INFINITY,
            top: f32::NEG_INFINITY,
            right: f32::NEG_INFINITY,
            bottom: f32::INFINITY,
        };
        for point in paths.iter().flatten() {
            extents.left = extents.left.min(point.x - pad);
            extents.right = extents.right.max(point.x + pad);
            extents.bottom = extents.bottom.min(point.y - pad);
            extents.top = extents.top.max(point.y + pad);
        }
        let set_rect = symbol!(
            library,
            FPDFAnnot_SetRect,
            unsafe extern "system" fn(Handle, *const FsRectF) -> i32
        );
        // SAFETY: the rectangle encloses the validated paths and the live annotation.
        if unsafe { set_rect(annot, &extents) } == 0 {
            return Err(PdfError::InvalidPage);
        }
        ink_appearance_content(&paths, color, width)
    } else {
        shape_appearance_content(subtype, &rect, color, width)
    };
    if !content.is_empty() {
        set_appearance_stream(annot, library, &content)?;
    }
    Ok(())
}

fn set_annotation_border_width(
    page: Handle,
    index: u32,
    annot: Resource,
    width: f32,
    target: Option<FsRectF>,
    library: &Library,
) -> Result<(), PdfError> {
    let set_border = symbol!(
        library,
        FPDFAnnot_SetBorder,
        unsafe extern "system" fn(Handle, f32, f32, f32) -> i32
    );
    let set_plain_border = |annot: &Resource| -> Result<(), PdfError> {
        // SAFETY: annot is live and width is validated.
        if unsafe { set_border(annot.get(), 0.0, 0.0, width) } == 0 {
            return Err(PdfError::Backend(
                "PDFium could not update the annotation border".into(),
            ));
        }
        rebuild_appearance(annot.get(), library)
    };
    let has_key = symbol!(
        library,
        FPDFAnnot_HasKey,
        unsafe extern "system" fn(Handle, *const c_char) -> i32
    );
    let has_bs = unsafe { has_key(annot.get(), c"BS".as_ptr()) } != 0;
    let subtype = symbol!(
        library,
        FPDFAnnot_GetSubtype,
        unsafe extern "system" fn(Handle) -> i32
    );
    if (target.is_none() && !has_bs) || unsafe { subtype(annot.get()) } != 15 {
        return set_plain_border(&annot);
    }
    let ink_count = symbol!(
        library,
        FPDFAnnot_GetInkListCount,
        unsafe extern "system" fn(Handle) -> c_ulong
    );
    let ink_path = symbol!(
        library,
        FPDFAnnot_GetInkListPath,
        unsafe extern "system" fn(Handle, c_ulong, *mut FsPointF, c_ulong) -> c_ulong
    );
    let count = unsafe { ink_count(annot.get()) };
    let mut rebuild = (1..=64).contains(&count);
    let mut paths: Vec<Vec<FsPointF>> = Vec::new();
    let mut total = 0usize;
    if rebuild {
        for path_index in 0..count {
            // SAFETY: annotation is ink and path_index is in range; a null
            // buffer returns the point count of the path.
            let points =
                unsafe { ink_path(annot.get(), path_index, std::ptr::null_mut(), 0) } as usize;
            if points == 0 || total + points > 2048 {
                rebuild = false;
                break;
            }
            let mut buffer = vec![FsPointF { x: 0.0, y: 0.0 }; points];
            // SAFETY: buffer has room for `points` FS_POINTF values.
            let written = unsafe {
                ink_path(
                    annot.get(),
                    path_index,
                    buffer.as_mut_ptr(),
                    points as c_ulong,
                )
            } as usize;
            if written == 0 {
                rebuild = false;
                break;
            }
            buffer.truncate(written.min(points));
            total += buffer.len();
            paths.push(buffer);
        }
    }
    let get_rect = symbol!(
        library,
        FPDFAnnot_GetRect,
        unsafe extern "system" fn(Handle, *mut FsRectF) -> i32
    );
    let mut rect = FsRectF {
        left: 0.0,
        top: 0.0,
        right: 0.0,
        bottom: 0.0,
    };
    if !rebuild || unsafe { get_rect(annot.get(), &mut rect) } == 0 {
        return if target.is_some() {
            Err(PdfError::Unsupported)
        } else {
            set_plain_border(&annot)
        };
    }
    if let Some(target) = target {
        let width = rect.right - rect.left;
        let height = rect.top - rect.bottom;
        if width <= 0.0 || height <= 0.0 {
            return Err(PdfError::InvalidPage);
        }
        let sx = (target.right - target.left) / width;
        let sy = (target.top - target.bottom) / height;
        for point in paths.iter_mut().flatten() {
            point.x = target.left + (point.x - rect.left) * sx;
            point.y = target.bottom + (point.y - rect.bottom) * sy;
        }
        rect = target;
    }
    let get_color = symbol!(
        library,
        FPDFAnnot_GetColor,
        unsafe extern "system" fn(Handle, i32, *mut u32, *mut u32, *mut u32, *mut u32) -> i32
    );
    let (mut red, mut green, mut blue, mut alpha) = (0u32, 0u32, 0u32, 255u32);
    // SAFETY: out pointers are valid; color mode 0 is Color.
    let has_color =
        unsafe { get_color(annot.get(), 0, &mut red, &mut green, &mut blue, &mut alpha) } != 0;
    let color = if has_color {
        AnnotationColor {
            red: red.min(255) as u8,
            green: green.min(255) as u8,
            blue: blue.min(255) as u8,
            alpha: alpha.min(255) as u8,
        }
    } else {
        appearance_color(annot.get(), library).unwrap_or(AnnotationColor::YELLOW)
    };
    let get_string = symbol!(
        library,
        FPDFAnnot_GetStringValue,
        unsafe extern "system" fn(Handle, *const c_char, *mut u16, c_ulong) -> c_ulong
    );
    let contents = annot_string(get_string, annot.get(), c"Contents");
    let subject = annot_string(get_string, annot.get(), c"Subj");
    let get_flags = symbol!(
        library,
        FPDFAnnot_GetFlags,
        unsafe extern "system" fn(Handle) -> i32
    );
    let flags = unsafe { get_flags(annot.get()) };
    let create = symbol!(
        library,
        FPDFPage_CreateAnnot,
        unsafe extern "system" fn(Handle, i32) -> Handle
    );
    let remove = symbol!(
        library,
        FPDFPage_RemoveAnnot,
        unsafe extern "system" fn(Handle, i32) -> i32
    );
    let annot_index = symbol!(
        library,
        FPDFPage_GetAnnotIndex,
        unsafe extern "system" fn(Handle, Handle) -> i32
    );
    let close_annot = symbol!(
        library,
        FPDFPage_CloseAnnot,
        unsafe extern "system" fn(Handle)
    );
    let set_rect = symbol!(
        library,
        FPDFAnnot_SetRect,
        unsafe extern "system" fn(Handle, *const FsRectF) -> i32
    );
    let set_color = symbol!(
        library,
        FPDFAnnot_SetColor,
        unsafe extern "system" fn(Handle, i32, u32, u32, u32, u32) -> i32
    );
    let set_flags = symbol!(
        library,
        FPDFAnnot_SetFlags,
        unsafe extern "system" fn(Handle, i32) -> i32
    );
    let add_stroke = symbol!(
        library,
        FPDFAnnot_AddInkStroke,
        unsafe extern "system" fn(Handle, *const FsPointF, usize) -> i32
    );
    let set_string = symbol!(
        library,
        FPDFAnnot_SetStringValue,
        unsafe extern "system" fn(Handle, *const c_char, *const u16) -> i32
    );
    // SAFETY: page is live; subtype 15 is FPDF_ANNOT_INK.
    let raw = unsafe { create(page, 15) };
    if raw.is_null() {
        return Err(PdfError::Backend(
            "PDFium could not rebuild the ink annotation".into(),
        ));
    }
    let replacement = Resource::new(raw, close_annot, || "Invalid annotation".into())?;
    let populate = || -> Result<(), PdfError> {
        // SAFETY: replacement is live; rect, color and width are validated.
        if unsafe { set_rect(replacement.get(), &rect) } == 0
            || unsafe {
                set_color(
                    replacement.get(),
                    0,
                    u32::from(color.red),
                    u32::from(color.green),
                    u32::from(color.blue),
                    u32::from(color.alpha),
                )
            } == 0
            || unsafe { set_border(replacement.get(), 0.0, 0.0, width) } == 0
        {
            return Err(PdfError::Backend(
                "PDFium could not rebuild the ink annotation".into(),
            ));
        }
        if flags >= 0 && unsafe { set_flags(replacement.get(), flags) } == 0 {
            return Err(PdfError::Backend(
                "PDFium could not rebuild the ink annotation".into(),
            ));
        }
        if let Some(subject) = &subject
            && !set_annot_string(set_string, replacement.get(), c"Subj", subject)
        {
            return Err(PdfError::Backend(
                "PDFium could not rebuild the ink annotation".into(),
            ));
        }
        if let Some(contents) = &contents
            && !set_annot_string(set_string, replacement.get(), c"Contents", contents)
        {
            return Err(PdfError::Backend(
                "PDFium could not rebuild the ink annotation".into(),
            ));
        }
        for path in &paths {
            // SAFETY: replacement is live and path is a contiguous point array.
            if unsafe { add_stroke(replacement.get(), path.as_ptr(), path.len()) } < 0 {
                return Err(PdfError::Backend(
                    "PDFium could not rebuild the ink annotation".into(),
                ));
            }
        }
        rebuild_appearance(replacement.get(), library)?;
        Ok(())
    };
    if let Err(error) = populate() {
        let new_index = unsafe { annot_index(page, replacement.get()) };
        drop(replacement);
        if new_index >= 0 {
            unsafe { remove(page, new_index) };
        }
        return Err(error);
    }
    // Close the original handle before removing it from the page.
    drop(annot);
    if unsafe { remove(page, index as i32) } == 0 {
        let new_index = unsafe { annot_index(page, replacement.get()) };
        drop(replacement);
        if new_index >= 0 {
            unsafe { remove(page, new_index) };
        }
        return Err(PdfError::Backend(
            "PDFium could not replace the ink annotation".into(),
        ));
    }
    drop(replacement);
    Ok(())
}

/// Reads the first color operator from an annotation appearance stream when
/// `FPDFAnnot_GetColor` cannot (the annotation has `/AP`).
fn appearance_color(annot: Handle, library: &Library) -> Option<AnnotationColor> {
    // SAFETY: documented export name from fpdf_annot.h.
    let address = library.symbol(c"FPDFAnnot_GetAP");
    if address.is_null() {
        return None;
    }
    // SAFETY: signature matches FPDFAnnot_GetAP in fpdf_annot.h.
    let get_ap: unsafe extern "system" fn(Handle, i32, *mut u16, c_ulong) -> c_ulong =
        unsafe { std::mem::transmute::<*const c_void, _>(address) };
    // SAFETY: live annotation; null buffer returns the required byte length.
    let required = unsafe { get_ap(annot, 0, std::ptr::null_mut(), 0) } as usize;
    if required <= 2 || required > 64 * 1024 {
        return None;
    }
    let mut buffer = vec![0u16; required.div_ceil(2) + 1];
    // SAFETY: buffer has at least `required` bytes.
    let written =
        unsafe { get_ap(annot, 0, buffer.as_mut_ptr(), (buffer.len() * 2) as c_ulong) } as usize;
    let take = (written / 2).min(buffer.len());
    let end = buffer[..take]
        .iter()
        .position(|unit| *unit == 0)
        .unwrap_or(take);
    let content = String::from_utf16_lossy(&buffer[..end]);
    parse_appearance_color(&content)
}

fn parse_appearance_color(content: &str) -> Option<AnnotationColor> {
    let component = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
    let mut numbers: Vec<f32> = Vec::new();
    for token in content.split_whitespace() {
        if let Ok(value) = token.parse::<f32>() {
            if value.is_finite() {
                numbers.push(value);
                if numbers.len() > 4 {
                    numbers.remove(0);
                }
            }
            continue;
        }
        let rgb = match token {
            "rg" | "RG" if numbers.len() >= 3 => {
                let start = numbers.len() - 3;
                Some((
                    component(numbers[start]),
                    component(numbers[start + 1]),
                    component(numbers[start + 2]),
                ))
            }
            "g" | "G" if !numbers.is_empty() => {
                let gray = component(numbers[numbers.len() - 1]);
                Some((gray, gray, gray))
            }
            "k" | "K" if numbers.len() >= 4 => {
                let start = numbers.len() - 4;
                let (c, m, y, k) = (
                    numbers[start],
                    numbers[start + 1],
                    numbers[start + 2],
                    numbers[start + 3],
                );
                Some((
                    component((1.0 - c) * (1.0 - k)),
                    component((1.0 - m) * (1.0 - k)),
                    component((1.0 - y) * (1.0 - k)),
                ))
            }
            _ => None,
        };
        if let Some((red, green, blue)) = rgb {
            return Some(AnnotationColor {
                red,
                green,
                blue,
                alpha: 255,
            });
        }
        numbers.clear();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdfium_loader::tests::folder;

    #[test]
    fn parses_colors_from_appearance_streams() {
        let green = parse_appearance_color(
            "/GS gs .29803923 .78431374 .47058824 rg\n60 260 m 160 260 l h f",
        )
        .unwrap();
        assert_eq!((green.red, green.green, green.blue), (76, 200, 120));
        let stroke = parse_appearance_color("0 1 0 RG 1.25 w").unwrap();
        assert_eq!((stroke.red, stroke.green, stroke.blue), (0, 255, 0));
        let gray = parse_appearance_color("0.5 g 10 10 m").unwrap();
        assert_eq!((gray.red, gray.green, gray.blue), (128, 128, 128));
        let cmyk = parse_appearance_color("0 1 1 0 k").unwrap();
        assert_eq!((cmyk.red, cmyk.green, cmyk.blue), (255, 0, 0));
        assert!(parse_appearance_color("q 1 0 0 1 0 0 cm Q").is_none());
    }

    #[test]
    #[ignore = "requires the operator-supplied verified PDFium DLL"]
    fn opens_renders_extracts_and_switches_documents() {
        let dll = std::env::var_os("RSPDF_PDFIUM_DLL").expect("verified PDFium DLL");
        let engine = NativeEngine::new(dll);
        let cancel = Cancellation::default();
        let mut demo = engine
            .open(Path::new("tests/fixtures/demo.pdf"), &cancel)
            .unwrap();
        assert_eq!(demo.page_count(), Some(3));
        assert!(demo.metadata(&cancel).is_ok());
        let dimensions = demo.page_dimensions(0, &cancel).unwrap();
        assert!(dimensions.height_points > dimensions.width_points);
        let frame = demo.render_at_width(0, 900, &cancel).unwrap();
        assert_eq!((frame.width, frame.height), (900, 1274));
        assert_eq!(frame.pixels.len(), 900 * 1274 * 4);
        let demo_text = demo.extract_text(0, &cancel).unwrap();
        assert!(demo_text.contains("RSPDF"));
        let page_text = demo.text_page(0, &cancel).unwrap();
        assert!(page_text.text().contains("Page 1 of 3"));
        assert!(!page_text.chars.is_empty());
        assert!(page_text.chars.iter().any(|ch| ch.rect.is_some()));
        let query = crate::text::SearchQuery::new("rspdf", false, false).unwrap();
        assert_eq!(demo.search_page(0, &query, 10, &cancel).unwrap().len(), 1);
        assert!(matches!(
            demo.render(3, &cancel),
            Err(PdfError::InvalidPage)
        ));
        assert!(matches!(
            engine.open(Path::new("tests/fixtures/corrupt.pdf"), &cancel),
            Err(PdfError::InvalidDocument(_))
        ));
        assert!(matches!(
            engine.open(Path::new("tests/fixtures/protected.pdf"), &cancel),
            Err(PdfError::PasswordProtected)
        ));

        // Match the reader's transactional open: keep the prior document alive
        // until the new one renders successfully.
        let mut single = engine
            .open(Path::new("tests/fixtures/single.pdf"), &cancel)
            .unwrap();
        assert_eq!(single.page_count(), Some(1));
        assert_eq!(single.render_at_width(0, 108, &cancel).unwrap().width, 108);
        drop(demo);
        assert!(single.render(0, &cancel).is_ok());
        let mut form = engine
            .open(Path::new("tests/fixtures/form.pdf"), &cancel)
            .unwrap();
        let dimensions = form.page_dimensions(0, &cancel).unwrap();
        let frame = form.render_at_width(0, 900, &cancel).unwrap();
        let scale = f64::from(frame.width) / dimensions.width_points;
        let dark_pixels = (32..68)
            .flat_map(|y| (22..208).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let column = (f64::from(x) * scale) as usize;
                let row = frame.height as usize - 1 - (f64::from(y) * scale) as usize;
                let offset = (row * frame.width as usize + column) * 4;
                frame.pixels[offset..offset + 3]
                    .iter()
                    .all(|&channel| channel < 96)
            })
            .count();
        assert!(dark_pixels > 20, "expected widget ink inside fixture field");
        for file in ["protected.pdf", "corrupt.pdf"] {
            assert!(
                engine
                    .open(&Path::new("tests/fixtures").join(file), &cancel)
                    .is_err()
            );
        }
        let mut wide = engine
            .open(Path::new("tests/fixtures/wide.pdf"), &cancel)
            .unwrap();
        let frame = wide.render_at_width(0, 900, &cancel).unwrap();
        assert_eq!((frame.width, frame.height), (900, 6));
        assert_eq!(frame.pixels.len(), 900 * 6 * 4);
        let mut tall = engine
            .open(Path::new("tests/fixtures/tall.pdf"), &cancel)
            .unwrap();
        let frame = tall.render_at_width(0, 900, &cancel).unwrap();
        assert_eq!((frame.width, frame.height), (26, 3900));
        assert_eq!(frame.pixels.len(), 26 * 3900 * 4);
        cancel.cancel();
        assert!(matches!(
            single.render(0, &cancel),
            Err(PdfError::Cancelled)
        ));
    }

    #[test]
    #[ignore = "requires the operator-supplied verified PDFium DLL"]
    fn extracts_unicode_rotated_and_invalid_text_bounds() {
        let dll = std::env::var_os("RSPDF_PDFIUM_DLL").expect("verified PDFium DLL");
        let engine = NativeEngine::new(dll);
        let cancel = Cancellation::default();
        let mut unicode = engine
            .open(Path::new("tests/fixtures/text-unicode.pdf"), &cancel)
            .unwrap();
        let text = unicode.text_page(0, &cancel).unwrap();
        let value = text.text();
        for sample in [
            "Español",
            "Ελληνικά",
            "Русский",
            "中文",
            "😀",
            "e\u{301}",
            "fi",
        ] {
            assert!(value.contains(sample), "missing {sample:?} in {value:?}");
        }
        assert!(text.chars.iter().any(|ch| ch.unicode == 0xD83D));
        assert!(text.validate().is_ok());
        let mut rotated = engine
            .open(Path::new("tests/fixtures/text-rotated.pdf"), &cancel)
            .unwrap();
        let rotated_text = rotated.text_page(0, &cancel).unwrap();
        assert!(rotated_text.text().contains("Horizontal line"));
        assert!(rotated_text.text().contains("Vertical label"));
        assert!(rotated_text.chars.iter().any(|ch| ch.rect.is_some()));
        let mut basic = engine
            .open(Path::new("tests/fixtures/text-basic.pdf"), &cancel)
            .unwrap();
        assert_eq!(basic.page_count(), Some(3));
        let empty = basic.text_page(2, &cancel).unwrap();
        assert!(empty.is_empty());
        assert!(matches!(
            basic.text_page(3, &cancel),
            Err(PdfError::InvalidPage)
        ));
        let query = crate::text::SearchQuery::new("alpha", false, true).unwrap();
        let matches = basic.search_page(0, &query, 100, &cancel).unwrap();
        assert_eq!(matches.len(), 4);
        let first = matches[0];
        assert_eq!(
            basic
                .text_page(0, &cancel)
                .unwrap()
                .selection_text(first.start, first.start + first.count),
            "Alpha"
        );
        let mut scanned = engine
            .open(Path::new("tests/fixtures/scanned.pdf"), &cancel)
            .unwrap();
        let no_text = scanned.text_page(0, &cancel).unwrap();
        assert!(no_text.is_empty());
        let mut restricted = engine
            .open(Path::new("tests/fixtures/text-restricted.pdf"), &cancel)
            .unwrap();
        let caps = restricted.capabilities();
        assert!(caps.text && !caps.copy);
        assert_eq!(restricted.page_count(), Some(3));
        assert!(matches!(
            restricted.text_page(0, &cancel),
            Err(PdfError::Unsupported)
        ));
        assert!(basic.capabilities().copy);
        let mut many = engine
            .open(Path::new("tests/fixtures/text-many.pdf"), &cancel)
            .unwrap();
        let alpha = crate::text::SearchQuery::new("alpha", false, false).unwrap();
        let matches = many.search_page(39, &alpha, 10, &cancel).unwrap();
        assert_eq!(matches.len(), 2);
        cancel.cancel();
        assert!(matches!(
            basic.text_page(0, &cancel),
            Err(PdfError::Cancelled)
        ));
    }

    #[test]
    #[ignore = "requires the operator-supplied verified PDFium DLL"]
    fn inserted_jpeg_survives_save_and_reopen() {
        let dll = std::env::var_os("RSPDF_PDFIUM_DLL").expect("verified PDFium DLL");
        let engine = NativeEngine::new(dll);
        let cancel = Cancellation::default();
        let source = Path::new("tests/fixtures/text-basic.pdf");
        let before = std::fs::read(source).unwrap();
        let jpeg = std::fs::read("tests/fixtures/sample-image.jpg").unwrap();
        assert_eq!(crate::engine::jpeg_dimensions(&jpeg), Some((160, 100)));
        let mut document = engine.open(source, &cancel).unwrap();
        let frame_before = document.render_at_width(0, 420, &cancel).unwrap();
        let colored_before = colored_pixels_in_image(&frame_before);
        assert!(
            colored_before < 50,
            "fixture region must be empty before insertion: {colored_before}"
        );
        let height = 0.3 * (420.0 / 320.0) * (100.0 / 160.0);
        document
            .insert_image(0, &jpeg, 0.4, 0.3, 0.3, height, &cancel)
            .unwrap();
        // The buffer and callback passed to LoadJpegFileInline are gone here.
        let frame = document.render_at_width(0, 420, &cancel).unwrap();
        let colored = colored_pixels_in_image(&frame);
        assert!(
            colored > 2000,
            "image must render before saving: {colored} colored pixels"
        );
        let mut saved = Vec::new();
        document.save_as_copy(&mut saved, &cancel).unwrap();
        assert!(saved.len() > before.len());
        let saved_text = String::from_utf8_lossy(&saved);
        assert!(saved_text.contains("/DCTDecode"), "missing JPEG stream");
        assert!(saved_text.contains("/Image"), "missing image XObject");
        let folder = folder("jpeg");
        let destination = folder.join("inserted.pdf");
        std::fs::write(&destination, &saved).unwrap();
        let mut reopened = engine.open(&destination, &cancel).unwrap();
        assert!(reopened.editable());
        let frame_after = reopened.render_at_width(0, 420, &cancel).unwrap();
        let colored_after = colored_pixels_in_image(&frame_after);
        assert_eq!(colored_after, colored, "image must render after reopening");
        assert!(reopened.extract_text(0, &cancel).unwrap().contains("RSPDF"));
        drop(reopened);
        drop(document);
        std::fs::remove_dir_all(folder).unwrap();
        assert_eq!(std::fs::read(source).unwrap(), before, "original changed");
    }

    #[test]
    #[ignore = "requires the operator-supplied verified PDFium DLL"]
    fn inserted_png_survives_save_and_reopen() {
        let dll = std::env::var_os("RSPDF_PDFIUM_DLL").expect("verified PDFium DLL");
        let engine = NativeEngine::new(dll);
        let cancel = Cancellation::default();
        let source = Path::new("tests/fixtures/text-basic.pdf");
        let before = std::fs::read(source).unwrap();
        let png = std::fs::read("tests/fixtures/sample-image.png").unwrap();
        assert_eq!(crate::engine::image_dimensions(&png), Some((160, 100)));
        let mut document = engine.open(source, &cancel).unwrap();
        let frame_before = document.render_at_width(0, 420, &cancel).unwrap();
        let colored_before = colored_pixels_in_image(&frame_before);
        assert!(
            colored_before < 50,
            "fixture region must be empty before insertion: {colored_before}"
        );
        let height = 0.3 * (420.0 / 320.0) * (100.0 / 160.0);
        document
            .insert_image(0, &png, 0.4, 0.3, 0.3, height, &cancel)
            .unwrap();
        let frame = document.render_at_width(0, 420, &cancel).unwrap();
        let colored = colored_pixels_in_image(&frame);
        assert!(
            colored > 2000,
            "PNG image must render before saving: {colored} colored pixels"
        );
        let mut saved = Vec::new();
        document.save_as_copy(&mut saved, &cancel).unwrap();
        let saved_text = String::from_utf8_lossy(&saved);
        assert!(saved_text.contains("/Image"), "missing image XObject");
        assert!(
            saved_text.contains("/SMask"),
            "RGBA PNG must keep its alpha soft mask"
        );
        let folder = folder("png");
        let destination = folder.join("inserted.pdf");
        std::fs::write(&destination, &saved).unwrap();
        let mut reopened = engine.open(&destination, &cancel).unwrap();
        let frame_after = reopened.render_at_width(0, 420, &cancel).unwrap();
        let colored_after = colored_pixels_in_image(&frame_after);
        assert_eq!(colored_after, colored, "PNG must render after reopening");
        drop(reopened);
        drop(document);
        std::fs::remove_dir_all(folder).unwrap();
        assert_eq!(std::fs::read(source).unwrap(), before, "original changed");
    }

    #[test]
    #[ignore = "requires the operator-supplied verified PDFium DLL"]
    fn page_objects_can_be_selected_moved_scaled_removed_and_text_edited() {
        let dll = std::env::var_os("RSPDF_PDFIUM_DLL").expect("verified PDFium DLL");
        let engine = NativeEngine::new(dll);
        let cancel = Cancellation::default();
        let source = Path::new("tests/fixtures/text-basic.pdf");
        let before = std::fs::read(source).unwrap();
        let png = std::fs::read("tests/fixtures/sample-image.png").unwrap();
        let mut document = engine.open(source, &cancel).unwrap();
        document
            .insert_text(
                0,
                "OLDTOKEN",
                0.2,
                0.2,
                18.0,
                AnnotationColor {
                    red: 0,
                    green: 0,
                    blue: 0,
                    alpha: 255,
                },
                &cancel,
            )
            .unwrap();
        let height = 0.3 * (420.0 / 320.0) * (100.0 / 160.0);
        document
            .insert_image(0, &png, 0.4, 0.3, 0.3, height, &cancel)
            .unwrap();
        let objects = document.list_page_objects(0, &cancel).unwrap();
        assert!(objects.len() <= MAX_PAGE_OBJECTS);
        let image = objects
            .iter()
            .find(|object| object.kind == PageObjectKind::Image)
            .expect("inserted image object")
            .clone();
        assert!(image.movable && image.resizable, "{image:?}");
        assert_eq!(image.pixel_size, Some((160, 100)));
        let image_index = image.index as usize;
        assert_eq!(
            image_index + 1,
            objects.len(),
            "image is last after insertion"
        );
        let original_image_bounds = image.bounds;
        let original_image_width = original_image_bounds.right - original_image_bounds.left;
        let original_image_height = original_image_bounds.bottom - original_image_bounds.top;

        document
            .move_object(0, image.index, image.generation, 0.1, 0.05, &cancel)
            .unwrap();
        let moved = document.list_page_objects(0, &cancel).unwrap();
        let moved_image = moved
            .iter()
            .find(|object| object.kind == PageObjectKind::Image)
            .unwrap()
            .clone();
        assert!(
            (moved_image.bounds.left - original_image_bounds.left - 0.1).abs() < 0.01,
            "{moved_image:?}"
        );
        assert!(
            (moved_image.bounds.top - original_image_bounds.top - 0.05).abs() < 0.01,
            "{moved_image:?}"
        );
        assert!(moved_image.generation > image.generation);
        assert!(
            document
                .move_object(0, image.index, image.generation, 0.01, 0.01, &cancel)
                .is_err(),
            "stale generation must be rejected"
        );
        document
            .scale_object(
                0,
                moved_image.index,
                moved_image.generation,
                0.5,
                0.5,
                &cancel,
            )
            .unwrap();
        let scaled = document.list_page_objects(0, &cancel).unwrap();
        let scaled_image = scaled
            .iter()
            .find(|object| object.kind == PageObjectKind::Image)
            .unwrap()
            .clone();
        let scaled_width = scaled_image.bounds.right - scaled_image.bounds.left;
        let scaled_height = scaled_image.bounds.bottom - scaled_image.bounds.top;
        assert!(
            (scaled_width - original_image_width * 0.5).abs() < 0.01,
            "{scaled_image:?}"
        );
        assert!(
            (scaled_height - original_image_height * 0.5).abs() < 0.01,
            "{scaled_image:?}"
        );
        assert_eq!(scaled_image.pixel_size, Some((160, 100)));

        let text = scaled
            .iter()
            .find(|object| object.text.as_deref() == Some("OLDTOKEN"))
            .expect("inserted text object")
            .clone();
        assert!(text.text_editable, "{text:?}");
        assert!(text.movable, "{text:?}");
        assert_eq!(text.font.as_deref(), Some("Helvetica"));
        assert!((text.font_size.unwrap_or(0.0) - 18.0).abs() < 0.1);
        assert!(text.color.is_some());
        let old_text_bounds = text.bounds;
        document
            .move_object(0, text.index, text.generation, -0.05, 0.02, &cancel)
            .unwrap();
        let moved_text = document
            .list_page_objects(0, &cancel)
            .unwrap()
            .into_iter()
            .find(|object| object.text.as_deref() == Some("OLDTOKEN"))
            .expect("moved text");
        assert!(
            (moved_text.bounds.left - old_text_bounds.left + 0.05).abs() < 0.02,
            "{moved_text:?}"
        );
        assert!(
            (moved_text.bounds.top - old_text_bounds.top - 0.02).abs() < 0.02,
            "{moved_text:?}"
        );
        document
            .set_object_text(
                0,
                moved_text.index,
                moved_text.generation,
                "NEWTOKEN",
                &cancel,
            )
            .unwrap();
        let edited = document.list_page_objects(0, &cancel).unwrap();
        assert!(
            edited
                .iter()
                .any(|object| object.text.as_deref() == Some("NEWTOKEN"))
        );
        assert!(
            !edited
                .iter()
                .any(|object| object.text.as_deref() == Some("OLDTOKEN"))
        );
        let edited_text = edited
            .iter()
            .find(|object| object.text.as_deref() == Some("NEWTOKEN"))
            .unwrap();
        assert_eq!(edited_text.font.as_deref(), Some("Helvetica"));
        assert!((edited_text.font_size.unwrap_or(0.0) - 18.0).abs() < 0.1);
        assert!(edited_text.color.is_some());
        let edited_bounds = edited_text.bounds;
        assert!(
            (edited_bounds.left - moved_text.bounds.left).abs() < 0.02,
            "position must be kept"
        );
        assert!(
            document
                .set_object_text(0, edited_text.index, edited_text.generation, "😀", &cancel)
                .is_err(),
            "unsupported glyph must be rejected"
        );
        let after_unsupported = document.list_page_objects(0, &cancel).unwrap();
        assert!(
            after_unsupported
                .iter()
                .any(|object| object.text.as_deref() == Some("NEWTOKEN"))
        );
        let image_now = after_unsupported
            .iter()
            .find(|object| object.kind == PageObjectKind::Image)
            .unwrap();
        document
            .remove_object(0, image_now.index, image_now.generation, &cancel)
            .unwrap();
        let after_remove = document.list_page_objects(0, &cancel).unwrap();
        assert!(
            !after_remove
                .iter()
                .any(|object| object.kind == PageObjectKind::Image)
        );
        assert!(
            after_remove
                .iter()
                .any(|object| object.text.as_deref() == Some("NEWTOKEN"))
        );
        let mut saved = Vec::new();
        document.save_as_copy(&mut saved, &cancel).unwrap();
        let folder = folder("objects");
        let destination = folder.join("edited.pdf");
        std::fs::write(&destination, &saved).unwrap();
        let mut reopened = engine.open(&destination, &cancel).unwrap();
        let text_after = reopened.extract_text(0, &cancel).unwrap();
        assert!(text_after.contains("NEWTOKEN"), "{text_after}");
        assert!(!text_after.contains("OLDTOKEN"), "{text_after}");
        assert!(text_after.contains("RSPDF"), "neighbour text must remain");
        let reopened_objects = reopened.list_page_objects(0, &cancel).unwrap();
        assert!(
            !reopened_objects
                .iter()
                .any(|object| object.kind == PageObjectKind::Image)
        );
        assert!(
            reopened_objects
                .iter()
                .any(|object| object.text.as_deref() == Some("NEWTOKEN"))
        );
        drop(reopened);
        drop(document);
        std::fs::remove_dir_all(folder).unwrap();
        assert_eq!(std::fs::read(source).unwrap(), before, "original changed");
    }

    /// Counts colored pixels in the inserted image rectangle at 420x320.
    /// Builds a small PDF in memory: one page with text, a red square, a text
    /// field and a combo box. Needs no fixture files.
    fn synthetic_pdf() -> Vec<u8> {
        let content = "BT /F1 24 Tf 20 250 Td (Hello RSPDF) Tj ET\n1 0 0 rg 20 20 100 100 re f";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R 7 0 R] \
             /DR << /Font << /F1 5 0 R >> >> /DA (/F1 12 Tf 0 g) >> >>"
                .to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 300] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R 7 0 R] >>"
                .to_string(),
            format!(
                "<< /Length {} >>\nstream\n{content}\nendstream",
                content.len()
            ),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (city) /V (Bogota) \
             /Rect [20 200 180 220] /F 4 /P 3 0 R /DA (/F1 12 Tf 0 g) >>"
                .to_string(),
            "<< /Type /Annot /Subtype /Widget /FT /Ch /Ff 131072 /T (size) /V (Large) \
             /Opt [(Small) (Large)] /Rect [20 160 180 180] /F 4 /P 3 0 R /DA (/F1 12 Tf 0 g) >>"
                .to_string(),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (index, object) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{object}\nendobj\n", index + 1).as_bytes());
        }
        let xref = pdf.len();
        let size = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
        for offset in offsets {
            pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n")
                .as_bytes(),
        );
        pdf
    }

    /// 16x16 black grayscale JPEG.
    #[rustfmt::skip]
    const BLACK_JPEG: [u8; 161] = [
        0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
        0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x1b, 0x12, 0x14, 0x17, 0x14, 0x11, 0x1b,
        0x17, 0x16, 0x17, 0x1e, 0x1c, 0x1b, 0x20, 0x28, 0x42, 0x2b, 0x28, 0x25, 0x25, 0x28, 0x51, 0x3a,
        0x3d, 0x30, 0x42, 0x60, 0x55, 0x65, 0x64, 0x5f, 0x55, 0x5d, 0x5b, 0x6a, 0x78, 0x99, 0x81, 0x6a,
        0x71, 0x90, 0x73, 0x5b, 0x5d, 0x85, 0xb5, 0x86, 0x90, 0x9e, 0xa3, 0xab, 0xad, 0xab, 0x67, 0x80,
        0xbc, 0xc9, 0xba, 0xa6, 0xc7, 0x99, 0xa8, 0xab, 0xa4, 0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x10,
        0x00, 0x10, 0x01, 0x01, 0x11, 0x00, 0xff, 0xc4, 0x00, 0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0xff, 0xc4, 0x00,
        0x14, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00, 0x99, 0x01, 0xff,
        0xd9,
    ];

    /// Returns the BGR value at normalized displayed-page coordinates.
    fn pixel(frame: &Frame, x: f64, y: f64) -> [u8; 3] {
        let (width, height) = (frame.width as usize, frame.height as usize);
        let column = (x * width as f64) as usize;
        let row = height - 1 - (y * height as f64) as usize;
        let offset = (row * width + column) * 4;
        frame.pixels[offset..offset + 3].try_into().unwrap()
    }

    #[test]
    #[ignore = "requires the operator-supplied verified PDFium library"]
    fn synthetic_document_opens_renders_edits_and_survives_save() {
        let library = std::env::var_os("RSPDF_PDFIUM_DLL").expect("verified PDFium library");
        let engine = NativeEngine::new(library);
        let cancel = Cancellation::default();
        let folder = folder("synthetic");
        let source = folder.join("source.pdf");
        std::fs::write(&source, synthetic_pdf()).unwrap();

        let mut document = engine.open(&source, &cancel).unwrap();
        assert_eq!(document.page_count(), Some(1));
        let frame = document.render_at_width(0, 400, &cancel).unwrap();
        assert_eq!((frame.width, frame.height), (400, 600));
        assert_eq!(pixel(&frame, 0.3, 0.8), [0, 0, 255], "red square");
        assert_eq!(pixel(&frame, 0.9, 0.9), [255, 255, 255], "blank paper");
        let text = document.extract_text(0, &cancel).unwrap();
        assert!(text.contains("Hello RSPDF"), "{text:?}");

        let fields = document.list_form_fields(0, &cancel).unwrap();
        assert_eq!(fields.len(), 2);
        assert_eq!((&*fields[0].name, &*fields[0].value), ("city", "Bogota"));
        assert_eq!((&*fields[1].name, &*fields[1].value), ("size", "Large"));
        assert_eq!(fields[1].options, ["Small", "Large"]);

        let note = "Revisi\u{f3}n \u{1f600}";
        let rect = TextRect {
            left: 0.1,
            top: 0.1,
            right: 0.5,
            bottom: 0.2,
        };
        document
            .add_annotation(
                0,
                AnnotationKind::Highlight,
                AnnotationColor::YELLOW,
                &[rect],
                Some(note),
                None,
                &cancel,
            )
            .unwrap();
        let stroke = AnnotationStroke {
            width: 3.0,
            paths: vec![
                vec![(0.1, 0.5), (0.3, 0.55), (0.5, 0.5)],
                vec![(0.1, 0.6), (0.5, 0.6)],
            ],
        };
        document
            .add_annotation(
                0,
                AnnotationKind::Ink,
                AnnotationColor::BLUE,
                &[],
                None,
                Some(&stroke),
                &cancel,
            )
            .unwrap();
        document
            .insert_image(0, &BLACK_JPEG, 0.7, 0.7, 0.2, 0.1, &cancel)
            .unwrap();
        document.set_page_rotation(0, 1, &cancel).unwrap();
        assert_eq!(document.page_rotation(0, &cancel).unwrap(), 1);
        document.set_page_rotation(0, 0, &cancel).unwrap();

        let mut saved = Vec::new();
        document.save_as_copy(&mut saved, &cancel).unwrap();
        let copy = folder.join("copy.pdf");
        std::fs::write(&copy, &saved).unwrap();
        let mut reopened = engine.open(&copy, &cancel).unwrap();
        let annotations = reopened.list_annotations(&cancel).unwrap();
        let find = |kind| {
            annotations
                .iter()
                .find(|annotation| annotation.kind == kind)
        };
        assert_eq!(
            find(AnnotationKind::Highlight).expect("highlight").contents,
            note
        );
        assert!(find(AnnotationKind::Ink).is_some(), "ink annotation");
        let frame = reopened.render_at_width(0, 400, &cancel).unwrap();
        assert_eq!(pixel(&frame, 0.8, 0.75), [0, 0, 0], "inserted JPEG");
        assert_eq!(pixel(&frame, 0.3, 0.8), [0, 0, 255], "red square");

        let corrupt = folder.join("corrupt.pdf");
        std::fs::write(&corrupt, b"%PDF-1.7\nnot a document").unwrap();
        assert!(matches!(
            engine.open(&corrupt, &cancel),
            Err(PdfError::InvalidDocument(_))
        ));
        drop(reopened);
        drop(document);
        std::fs::remove_dir_all(folder).unwrap();
    }

    fn colored_pixels_in_image(frame: &Frame) -> usize {
        let width = u32::try_from(frame.width).expect("frame width");
        let mut count = 0;
        for y in 145..=222 {
            for x in 168..=293 {
                let offset = ((y * width + x) * 4) as usize;
                let pixel = &frame.pixels[offset..offset + 3];
                let max = pixel.iter().copied().max().unwrap_or(0);
                let min = pixel.iter().copied().min().unwrap_or(0);
                if max.saturating_sub(min) > 25 {
                    count += 1;
                }
            }
        }
        count
    }
}
