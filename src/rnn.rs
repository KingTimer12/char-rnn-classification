use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    prelude::Backend,
    tensor::Tensor,
};

pub struct RnnConfig {
    pub input_size: usize,
    pub hidden_size: usize,
}

impl RnnConfig {
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self {
            input_size,
            hidden_size,
        }
    }

    pub fn init<B: Backend>(&self, device: &B::Device) -> Rnn<B> {
        let input_to_hidden = LinearConfig::new(self.input_size, self.hidden_size).init(device);
        let hidden_to_hidden = LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        Rnn::new(input_to_hidden, hidden_to_hidden, self.hidden_size)
    }
}

#[derive(Module, Debug)]
pub struct Rnn<B: Backend> {
    input_to_hidden: Linear<B>,
    hidden_to_hidden: Linear<B>,
    hidden_size: usize,
}

impl<B: Backend> Rnn<B> {
    pub fn new(
        input_to_hidden: Linear<B>,
        hidden_to_hidden: Linear<B>,
        hidden_size: usize,
    ) -> Self {
        Self {
            input_to_hidden,
            hidden_to_hidden,
            hidden_size,
        }
    }

    pub fn forward(
        &self,
        input: Tensor<B, 2>,
        hidden: Tensor<B, 2>,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let input_transformed = self.input_to_hidden.forward(input);
        let hidden_transformed = self.hidden_to_hidden.forward(hidden);

        let new_hidden = (input_transformed + hidden_transformed).tanh();
        (new_hidden.clone(), new_hidden)
    }

    pub fn forward_with_init(&self, input: Tensor<B, 2>) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let [total_steps, _] = input.dims();
        let device = &input.device();

        // Initialize hidden state with batch size 1 (will be updated per batch item)
        let mut hidden = Tensor::zeros([1, self.hidden_size], device);

        // Process each timestep sequentially
        for i in 0..total_steps {
            let input_step = input.clone().slice([i..i + 1, 0..input.dims()[1]]);
            let (_, new_hidden) = self.forward(input_step, hidden);
            hidden = new_hidden;
        }

        (hidden.clone(), hidden)
    }
}
