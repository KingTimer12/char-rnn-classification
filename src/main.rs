#![recursion_limit = "512"]
use burn::{
    backend::{wgpu::WgpuDevice, Autodiff, Wgpu},
    optim::SgdConfig,
};

use crate::{
    data::{get_uniq_labels, ALLOWED_CHARS},
    training::TrainingConfig,
};

mod batcher;
mod data;
mod dataset;
mod downloader;
mod evaluation;
mod inference;
mod log_softmax;
mod model;
mod rnn;
mod training;

type MyBackend = Wgpu<f32, i32>;
type MyAutodiffBackend = Autodiff<MyBackend>;

fn main() {
    let downloader = downloader::DataDownloader::new();
    downloader.download();
    downloader.extract();

    let device = WgpuDevice::default();

    let artifact_dir = std::path::Path::new("artifacts");
    if !artifact_dir.exists() {
        let n_hidden = 128;
        let n_categories = get_uniq_labels().len(); // Number of categories in the dataset
        let model_config = model::CharRnnConfig::new(ALLOWED_CHARS.len(), n_hidden, n_categories);
        let sgd_config = SgdConfig::new();
        training::train::<MyAutodiffBackend>(
            artifact_dir.as_os_str().to_str().unwrap(),
            TrainingConfig::new(model_config, sgd_config),
            device.clone(),
        );
    }

    inference::infer::<MyAutodiffBackend>(artifact_dir.as_os_str().to_str().unwrap(), device);
    // let item = NamesDataset::test().get(0).unwrap();
    // inference::infer::<MyAutodiffBackend>(artifact_dir.as_os_str().to_str().unwrap(), device, item);
    // let rnn = model::CharRNNConfig::new(ALLOWED_CHARS.len(), n_hidden, n_categories).init::<MyAutodiffBackend>(&device);
    // println!("{rnn:2}");
    // let input = line_to_tensor::<MyAutodiffBackend>("Albert", &device);
    // let output = rnn.forward(input);
    // println!("Output: {:2}", output.0);
}
