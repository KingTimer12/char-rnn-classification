use burn::{
    module::Module,
    prelude::Backend,
    tensor::{self, Tensor},
};
use std::marker::PhantomData;

#[derive(Module, Debug)]
pub struct LogSoftmax<B: Backend> {
    dims: usize,
    _phantom: PhantomData<B>,
}
impl<B: Backend> LogSoftmax<B> {
    pub fn new(dims: usize) -> Self {
        Self {
            dims,
            _phantom: PhantomData,
        }
    }

    pub fn forward<const D: usize>(&self, input: Tensor<B, D>) -> Tensor<B, D> {
        tensor::activation::log_softmax(input, self.dims)
    }
}
