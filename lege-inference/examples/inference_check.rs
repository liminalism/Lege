//! Read a little-endian f32 tensor and write one file per graph output.
use anyhow::{Context, Result, ensure};
use lege_inference::vision::{OnnxSession, Tensor};
use std::{fs, time::Instant};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() == 6,
        "expected provider model shape input output-prefix"
    );
    let dims = args[3]
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<i64>, _>>()?;
    let bytes = fs::read(&args[4])?;
    ensure!(bytes.len() % 4 == 0, "short input");
    let input = Tensor::new(
        dims.iter().map(|&n| n as usize).collect(),
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
    )?;
    let t = Instant::now();
    let model = OnnxSession::from_path_with_input_dims(&args[2], Some(&dims))?;
    let parse = t.elapsed();
    let t = Instant::now();
    let outputs = match args[1].as_str() {
        "cpu" => {
            let job = lege_inference::vision::InferenceJob::process()?;
            let session = model.compile_for(job)?;
            ensure!(
                session.selection().provider == lege_inference::vision::Provider::NativeCpu,
                "wrong provider"
            );
            let setup = t.elapsed();
            let first = Instant::now();
            let outputs = session.run(&input)?;
            if std::env::var_os("LEGE_CPU_SERIES").is_some() {
                use std::io::Write;
                println!(
                    "ready {} {}",
                    (parse + setup).as_micros(),
                    first.elapsed().as_micros()
                );
                std::io::stdout().flush()?;
                for line in std::io::stdin().lines() {
                    ensure!(line? == "run", "expected run");
                    let start = Instant::now();
                    let current = session.run(&input)?;
                    let elapsed = start.elapsed();
                    ensure!(current == outputs, "changed result");
                    println!("{}", elapsed.as_micros());
                    std::io::stdout().flush()?;
                }
            }
            if std::env::var_os("LEGE_CPU_BENCH").is_some() {
                let mut samples = [Vec::new(), Vec::new()];
                for round in 0..12 {
                    for index in [round % 2, 1 - round % 2] {
                        let start = Instant::now();
                        let current = if index == 0 {
                            model.run_cpu(&input)?
                        } else {
                            session.run(&input)?
                        };
                        let micros = start.elapsed().as_micros();
                        ensure!(current == outputs, "warm result differs at round {round}");
                        if round >= 2 {
                            samples[index].push(micros);
                        }
                    }
                }
                eprintln!("paired_us={samples:?}");
            }
            ensure!(job.probe_count() == 0, "GPU probed");
            outputs
        }
        "reference" => model.run_cpu(&input)?,
        "gpu" => {
            let gpu = model.compile_gpu()?;
            ensure!(!gpu.is_cpu_adapter(), "expected hardware");
            eprintln!("adapter={}", gpu.adapter_name());
            gpu.run_named(&std::collections::HashMap::from([(
                model.input_name().to_owned(),
                input,
            )]))?
        }
        _ => anyhow::bail!("unknown provider"),
    };
    eprintln!("parse={parse:?} run={:?}", t.elapsed());
    ensure!(
        !outputs.is_empty() && outputs.len() == model.output_names().len(),
        "missing outputs"
    );
    for (i, name) in model.output_names().iter().enumerate() {
        let y = outputs.get(name).context("output absent")?;
        ensure!(y.data.iter().all(|v| v.is_finite()), "nonfinite {name}");
        println!("{name}\t{:?}", y.shape);
        fs::write(format!("{}-{i}", args[5]), bytemuck::cast_slice(&y.data))?;
    }
    Ok(())
}
