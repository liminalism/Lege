use std::{env, fs, io::Write, time::Instant};
use tract_linalg::multithread::{Executor, set_default_executor};
use tract_onnx::prelude::*;

fn main() -> TractResult<()> {
    let args: Vec<_> = env::args().collect();
    let threads: usize = args[1].parse()?;
    if threads > 1 {
        set_default_executor(Executor::multithread(threads));
    }
    let shape = args[3]
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<usize>, _>>()?;
    let raw = fs::read(&args[4])?;
    let data: Vec<f32> = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let input = Tensor::from_shape(&shape, &data)?.into_tvalue();
    let start = Instant::now();
    let model = tract_onnx::onnx()
        .model_for_path(&args[2])?
        .with_input_fact(0, f32::fact(shape.as_slice()).into())?
        .into_optimized()?
        .into_runnable()?;
    let setup = start.elapsed();
    let first = Instant::now();
    let outputs = model.run(tvec!(input.clone()))?;
    println!(
        "ready {} {}",
        setup.as_micros(),
        first.elapsed().as_micros()
    );
    std::io::stdout().flush()?;
    for line in std::io::stdin().lines() {
        assert_eq!(line?, "run");
        let start = Instant::now();
        let y = model.run(tvec!(input.clone()))?;
        let elapsed = start.elapsed();
        assert_eq!(y.len(), outputs.len());
        for (a, b) in y.iter().zip(&outputs) {
            assert_eq!(a.shape(), b.shape());
            assert!(a.try_as_plain_ram()?.as_bytes() == b.try_as_plain_ram()?.as_bytes());
        }
        println!("{}", elapsed.as_micros());
        std::io::stdout().flush()?;
    }
    for (i, y) in outputs.iter().enumerate() {
        let view = y.try_as_plain_ram()?;
        assert!(view.as_slice::<f32>()?.iter().all(|v| v.is_finite()));
        println!("{i}\t{:?}", y.shape());
        fs::write(format!("{}-{i}", args[5]), view.as_bytes())?;
    }
    Ok(())
}
