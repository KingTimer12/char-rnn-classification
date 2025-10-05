use std::fs;

use anyhow::Result;
use burn::{prelude::Backend, tensor::Tensor};
use unicode_normalization::UnicodeNormalization;
use walkdir::WalkDir;

#[derive(Clone, Default)]
pub struct BaseData {
    pub data: String,
    pub label: String,
}

pub const ALLOWED_CHARS: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,;'_";

pub fn unicode_to_ascii(s: &str) -> String {
    s.nfd()
        .filter(|c| c.is_ascii())
        .filter(|c| ALLOWED_CHARS.contains(*c))
        .collect::<String>()
}

// pub fn build_char_map() -> HashMap<char, usize> {
//     let mut map = HashMap::new();
//     for (i, ch) in ALLOWED_CHARS.chars().enumerate() {
//         map.insert(ch, i);
//     }
//     map
// }

pub fn load_names(data_dir: &str) -> Result<Vec<BaseData>> {
    // retorna Vec<(name, category)>
    let mut out = Vec::new();
    for entry in WalkDir::new(data_dir).min_depth(1).max_depth(1) {
        let e = entry?;
        if e.file_type().is_file() {
            let path = e.path();
            if let Some(ext) = path.extension() {
                if ext == "txt" {
                    let label = path.file_stem().unwrap().to_string_lossy().to_string();
                    let contents = fs::read_to_string(path)?;
                    for line in contents.lines() {
                        let name = unicode_to_ascii(line).trim().to_string();
                        if !name.is_empty() {
                            out.push(BaseData {
                                data: name,
                                label: label.clone(),
                            });
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

pub fn line_to_tensor<B: Backend>(line: &str, device: &B::Device) -> Tensor<B, 2> {
    let n_letters = ALLOWED_CHARS.len();
    let line_length = line.len();

    // Criar tensor zerado com shape [line_length, 1, n_letters]
    let mut tensor = Tensor::<B, 3>::zeros([line_length, 1, n_letters], device);

    // Preencher o tensor com one-hot encoding
    for (li, letter) in line.chars().enumerate() {
        if let Some(index) = ALLOWED_CHARS.find(letter) {
            // Definir o valor 1.0 na posição correspondente
            tensor = tensor.slice_assign(
                [li..li + 1, 0..1, index..index + 1],
                Tensor::ones([1, 1, 1], device),
            );
        }
    }

    tensor.squeeze::<2>(1)
}

// pub fn label_from_output<B: Backend>(
//     output: &Tensor<B, 2>,
//     output_labels: &[String],
// ) -> (String, usize) {
//     // Get the index of the maximum value
//     let argmax = output.clone().argmax(1);
//     let label_i = argmax.into_scalar().elem::<i32>() as usize;

//     (output_labels[label_i].clone(), label_i)
// }

pub fn get_uniq_labels() -> [String; 18] {
    let names_data = load_names("data/names").unwrap();

    // Create a mapping from unique labels to indices
    let mut unique_labels: Vec<String> = names_data
        .iter()
        .map(|f| f.label.clone())
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();
    unique_labels.sort();

    // Convert Vec to array
    unique_labels.try_into().unwrap()
}

#[cfg(test)]
mod tests {
    use burn::{
        backend::{Autodiff, Wgpu},
        tensor::Shape,
    };

    use super::*;

    type MyBackend = Wgpu<f32, i32>;
    type MyAutodiffBackend = Autodiff<MyBackend>;

    #[test]
    fn test_unicode_to_ascii() {
        let input = "Ślusàrski";
        let expected = "Slusarski";
        assert_eq!(unicode_to_ascii(input), expected);
    }

    #[test]
    fn test_line_to_tensor() {
        let device = burn::backend::wgpu::WgpuDevice::default();
        let line = "a";
        let tensor = line_to_tensor::<MyAutodiffBackend>(line, &device);

        // Verificar a forma do tensor
        assert_eq!(
            tensor.shape(),
            Shape::new([line.len(), 1, ALLOWED_CHARS.len()])
        );

        // assert_eq!(tensor.get(0, 0, a_index), 1.0);
        // assert_eq!(tensor.get(1, 0, a_upper_index), 1.0);
        let a: f32 = tensor.to_data().as_slice().unwrap()[0];
        assert_eq!(a, 1.0);
    }
}
