use burn::{
    data::dataloader::batcher::Batcher,
    prelude::Backend,
    tensor::{Int, Tensor},
};

use crate::{data::load_names, dataset::NameItem};

#[derive(Clone, Default)]
pub struct NamesBatcher {
    label_to_idx: std::collections::HashMap<String, i64>,
}

impl NamesBatcher {
    pub fn new() -> Self {
        let names_data = load_names("data/names").unwrap();
        let mut unique_labels: Vec<String> = names_data
            .iter()
            .map(|f| f.label.clone())
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .collect();
        unique_labels.sort();

        let label_to_idx: std::collections::HashMap<String, i64> = unique_labels
            .iter()
            .enumerate()
            .map(|(idx, label)| (label.clone(), idx as i64))
            .collect();
        Self {
            label_to_idx,
        }
    }
}

#[derive(Clone, Debug)]
pub struct NamesBatch<B: Backend> {
    pub data_tensor: Tensor<B, 2>,
    pub label_tensor: Tensor<B, 1, Int>,
    pub sequence_lengths: Vec<usize>, // Add this to track each sequence length
}

impl<B: Backend> Batcher<B, NameItem, NamesBatch<B>> for NamesBatcher {
    fn batch(&self, items: Vec<NameItem>, device: &<B as Backend>::Device) -> NamesBatch<B> {
        let label_tensor = items
            .iter()
            .map(|f| *self.label_to_idx.get(&f.label).unwrap())
            .map(|label_value| {
                Tensor::<B, 1, Int>::from_data(&[label_value][..], &B::Device::default())
            })
            .collect();

        let data_tensors: Vec<_> = items
            .iter()
            .map(|f| crate::data::line_to_tensor::<B>(&f.data, &B::Device::default()))
            .collect();

        let sequence_lengths: Vec<usize> = data_tensors.iter().map(|t| t.dims()[0]).collect();

        NamesBatch {
            data_tensor: Tensor::cat(data_tensors, 0).to_device(device),
            label_tensor: Tensor::cat(label_tensor, 0).to_device(device),
            sequence_lengths,
        }
    }
}
