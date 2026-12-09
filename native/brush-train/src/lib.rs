//! C entry point used by Pict2Obj to train a Gaussian Splatting model on the phone's GPU with
//! Brush. The dataset is a Nerfstudio folder (transforms.json + RGBA images whose alpha is the
//! object mask). Blocks until training ends, then writes `<export_dir>/<export_name>`.

use brush_process::DataSource;
use brush_process::burn_init_setup;
use brush_process::config::TrainStreamConfig;
use brush_process::create_process_with_device;
use brush_process::message::{ProcessMessage, TrainMessage};
use brush_render::AlphaMode;
use std::ffi::{CStr, c_char, c_void};
use tokio::sync::OnceCell;
use tokio_stream::StreamExt;

/// Called after training steps with the current iteration. Return 0 to stop training.
pub type ProgressCallback = extern "C" fn(iter: u32, splats: u32, user_data: *mut c_void) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Pict2ObjTrainOptions {
    pub steps: u32,
    pub max_resolution: u32,
    pub max_splats: u32,
    pub sh_degree: u32,
}

static DEVICE: OnceCell<brush_process::ProcessDevice> = OnceCell::const_new();

/// Returns 0 on success, 1 on error, 2 when cancelled by the callback.
///
/// # Safety
/// The string pointers must be valid null-terminated strings for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pict2obj_brush_train(
    dataset_dir: *const c_char,
    export_dir: *const c_char,
    export_name: *const c_char,
    options: Pict2ObjTrainOptions,
    progress: ProgressCallback,
    user_data: *mut c_void,
) -> i32 {
    if dataset_dir.is_null() || export_dir.is_null() || export_name.is_null() {
        return 1;
    }
    #[cfg(target_os = "android")]
    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info));

    // SAFETY: checked non-null above; the caller guarantees valid C strings.
    let (dataset, export_dir, export_name) = unsafe {
        (
            CStr::from_ptr(dataset_dir).to_string_lossy().into_owned(),
            CStr::from_ptr(export_dir).to_string_lossy().into_owned(),
            CStr::from_ptr(export_name).to_string_lossy().into_owned(),
        )
    };
    let user = user_data as usize;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let mut config = TrainStreamConfig::default();
        config.train_config.total_train_iters = options.steps.max(1);
        config.train_config.max_splats = options.max_splats.max(1000);
        config.train_config.growth_stop_iter = (options.steps * 3 / 4).max(1);
        config.model_config.sh_degree = options.sh_degree.min(3);
        config.load_config.max_resolution = options.max_resolution.max(64);
        config.load_config.alpha_mode = Some(AlphaMode::Transparent);
        config.process_config.export_every = options.steps.max(1);
        config.process_config.eval_every = u32::MAX;
        config.process_config.export_path = export_dir;
        config.process_config.export_name = export_name;

        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            // Android worker threads get small stacks by default; Brush's futures are large.
            .thread_stack_size(16 << 20)
            .build()
            .expect("tokio runtime")
            .block_on(async move {
                let device = DEVICE.get_or_init(burn_init_setup).await.clone();
                let mut process = create_process_with_device(DataSource::Path(dataset), device, async move |_| {
                    Some(config)
                });
                let mut splats = 0u32;
                while let Some(message) = process.stream.next().await {
                    match message {
                        Ok(ProcessMessage::TrainMessage(TrainMessage::RefineStep { cur_splat_count, .. })) => {
                            splats = cur_splat_count;
                        }
                        Ok(ProcessMessage::TrainMessage(TrainMessage::TrainStep { iter, .. })) => {
                            if progress(iter, splats, user as *mut c_void) == 0 {
                                return 2;
                            }
                        }
                        Ok(ProcessMessage::TrainMessage(TrainMessage::DoneTraining)) => {}
                        Ok(_) => {}
                        Err(error) => {
                            #[cfg(target_os = "android")]
                            log::error!("Brush training failed: {error:?}");
                            #[cfg(not(target_os = "android"))]
                            eprintln!("Brush training failed: {error:?}");
                            return 1;
                        }
                    }
                }
                0
            })
    }));
    result.unwrap_or(1)
}
