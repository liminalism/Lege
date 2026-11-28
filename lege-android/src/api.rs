//! JNI entry points. Each is wrapped in `catch_unwind` because the pipeline has reachable panics; that
//! needs `panic = "unwind"`, which the `android` profile restates on purpose.

#![allow(unsafe_code)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::time::Duration;

use jni::JNIEnv;
use jni::objects::{JClass, JObject, JString};
use jni::sys::{jboolean, jint, jlong, jobject};

use crate::bridge;
use crate::config;
use crate::progress;

fn guard<T>(
    env: &mut JNIEnv<'_>,
    what: &str,
    fallback: T,
    body: impl FnOnce(&mut JNIEnv<'_>) -> T,
) -> T {
    match catch_unwind(AssertUnwindSafe(|| body(env))) {
        Ok(value) => value,
        Err(payload) => {
            let detail = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_owned());
            log::error!("lege: panic in {what}: {detail}");
            bridge::throw(env, &format!("lege panicked in {what}: {detail}"));
            fallback
        }
    }
}

fn read_string(env: &mut JNIEnv<'_>, value: &JString<'_>, what: &str) -> anyhow::Result<String> {
    if value.is_null() {
        anyhow::bail!("{what} must not be null");
    }
    Ok(env.get_string(value)?.into())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_legeapp_lege_LegeNative_nativeInit(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    files_dir: JString<'_>,
    cache_dir: JString<'_>,
    memory_budget_mb: jint,
) {
    guard(&mut env, "nativeInit", (), |env| {
        let result = (|| -> anyhow::Result<()> {
            let files_dir = read_string(env, &files_dir, "filesDir")?;
            let cache_dir = read_string(env, &cache_dir, "cacheDir")?;

            lege::android::logging::init();

            let android_env = lege::android::AndroidEnv {
                files_dir: PathBuf::from(files_dir),
                cache_dir: PathBuf::from(cache_dir),
                memory_budget_mb: u32::try_from(memory_budget_mb).ok().filter(|mb| *mb > 0),
            };

            lege::android::init(android_env);

            // Deliberately not lege::install_termination_handler(): its POSIX SIGINT/SIGTERM handlers are wrong inside a JVM.
            lege::configure_runtime_env();

            Ok(())
        })();

        if let Err(error) = result {
            bridge::throw(env, &format!("lege init failed: {error:#}"));
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_legeapp_lege_LegeNative_nativeStartJob(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    input_path: JString<'_>,
    output_path: JString<'_>,
    params: JObject<'_>,
) -> jlong {
    guard(&mut env, "nativeStartJob", 0, |env| {
        let result = (|| -> anyhow::Result<u64> {
            if lege::android::env().is_none() {
                anyhow::bail!("nativeInit has not been called");
            }

            let input = read_string(env, &input_path, "inputPath")?;
            let output = read_string(env, &output_path, "outputPath")?;
            let config = config::from_java(env, &params)?;

            progress::prime();

            Ok(lege::progress::spawn_file_processing_task(
                PathBuf::from(input),
                PathBuf::from(output),
                config,
            ))
        })();

        match result {
            Ok(task_id) => task_id as jlong,
            Err(error) => {
                bridge::throw(env, &format!("lege could not start the job: {error:#}"));
                0
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_legeapp_lege_LegeNative_nativePollProgress(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    task_id: jlong,
    timeout_ms: jlong,
) -> jobject {
    guard(
        &mut env,
        "nativePollProgress",
        JObject::null().into_raw(),
        |env| {
            let task_id = task_id.max(0) as u64;
            let timeout = Duration::from_millis(timeout_ms.max(0) as u64);

            let Some(update) = progress::poll(task_id, timeout) else {
                return JObject::null().into_raw();
            };

            if progress::is_terminal(&update) {
                progress::forget(task_id);
            }

            match bridge::new_progress(env, &update) {
                Ok(object) => object.into_raw(),
                Err(error) => {
                    bridge::throw(env, &format!("lege could not build LegeProgress: {error}"));
                    JObject::null().into_raw()
                }
            }
        },
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_legeapp_lege_LegeNative_nativeCancel(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    task_id: jlong,
) -> jboolean {
    guard(&mut env, "nativeCancel", jboolean::from(false), |_env| {
        let task_id = task_id.max(0) as u64;
        jboolean::from(lege::progress::cancel_task(task_id))
    })
}
