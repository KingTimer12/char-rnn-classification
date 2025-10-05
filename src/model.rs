use crate::{
    batcher::NamesBatch,
    log_softmax::LogSoftmax,
    rnn::{Rnn, RnnConfig},
};
use burn::{
    module::Module,
    nn::{loss::CrossEntropyLossConfig, Linear, LinearConfig},
    prelude::Backend,
    tensor::{backend::AutodiffBackend, Int, Tensor},
    train::{ClassificationOutput, TrainOutput, TrainStep, ValidStep},
};

#[derive(serde::Deserialize, serde::Serialize, Clone, Debug)]
pub struct CharRnnConfig {
    pub input_size: usize,
    pub hidden_size: usize,
    pub output_size: usize,
}

impl CharRnnConfig {
    pub fn new(input_size: usize, hidden_size: usize, output_size: usize) -> Self {
        Self {
            input_size,
            hidden_size,
            output_size,
        }
    }

    pub fn init<B: Backend>(&self, device: &B::Device) -> CharRnn<B> {
        let rnn = RnnConfig::new(self.input_size, self.hidden_size).init(device);
        let hidden_to_output = LinearConfig::new(self.hidden_size, self.output_size).init(device);
        let softmax = LogSoftmax::new(1);
        CharRnn {
            rnn,
            hidden_to_output,
            softmax,
        }
    }
}

#[derive(Module, Debug)]
pub struct CharRnn<B: Backend> {
    rnn: Rnn<B>,
    hidden_to_output: Linear<B>,
    softmax: LogSoftmax<B>,
}

impl<B: Backend> CharRnn<B> {
    pub fn forward(&self, input: Tensor<B, 2>) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let (_, hidden) = self.rnn.forward_with_init(input);
        let output = self.hidden_to_output.forward(hidden.clone());
        let output = self.softmax.forward(output);
        (output, hidden)
    }

    pub fn forward_classification(
        &self,
        data_tensor: Tensor<B, 2>,
        label_tensor: Tensor<B, 1, Int>,
        sequence_lengths: Vec<usize>,
    ) -> ClassificationOutput<B> {
        let device = data_tensor.device();
        let mut outputs = Vec::new();
        let mut start = 0;

        // Process each sequence separately
        for seq_len in sequence_lengths {
            let seq_data = data_tensor
                .clone()
                .slice([start..start + seq_len, 0..data_tensor.dims()[1]]);
            let (output, _) = self.forward(seq_data);
            outputs.push(output);
            start += seq_len;
        }

        let output = Tensor::cat(outputs, 0);

        let loss = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(output.clone(), label_tensor.clone());
        ClassificationOutput::new(loss, output, label_tensor)
    }
}

// STEPS //

impl<B: AutodiffBackend> TrainStep<NamesBatch<B>, ClassificationOutput<B>> for CharRnn<B> {
    fn step(&self, batch: NamesBatch<B>) -> TrainOutput<ClassificationOutput<B>> {
        let item = self.forward_classification(
            batch.data_tensor,
            batch.label_tensor,
            batch.sequence_lengths,
        );

        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl<B: Backend> ValidStep<NamesBatch<B>, ClassificationOutput<B>> for CharRnn<B> {
    fn step(&self, batch: NamesBatch<B>) -> ClassificationOutput<B> {
        self.forward_classification(
            batch.data_tensor,
            batch.label_tensor,
            batch.sequence_lengths,
        )
    }
}
