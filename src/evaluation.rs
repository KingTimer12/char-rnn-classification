use crate::{batcher::NamesBatcher, data::get_uniq_labels, dataset::NamesDataset, model::CharRnn};
use burn::{
    data::{dataloader::batcher::Batcher, dataset::Dataset},
    tensor::backend::Backend,
};

pub fn evaluate<B: Backend>(
    model: CharRnn<B>,
    device: &B::Device,
) -> Result<(), Box<dyn std::error::Error>> {
    let classes = get_uniq_labels();
    let n_classes = classes.len();
    let test_dataset = NamesDataset::test();

    let batcher = NamesBatcher::new();

    println!("\nClasses found: {:?}", classes);
    println!("Number of classes: {}", n_classes);
    println!("Test dataset size: {}\n", test_dataset.len());

    let mut correct_per_class = vec![0usize; n_classes];
    let mut total_per_class = vec![0usize; n_classes];

    for i in 0..test_dataset.len() {
        let item = test_dataset.get(i).unwrap();
        let batch = batcher.batch(vec![item.clone()], device);
        let output = model.forward(batch.data_tensor).0;

        let output_data = output.clone().into_data();
        let pred_idx = output_data
            .iter::<f32>()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(idx, _)| idx)
            .unwrap();

        let label_idx = classes.iter().position(|l| l == &item.label).unwrap();

        total_per_class[label_idx] += 1;
        if pred_idx == label_idx {
            correct_per_class[label_idx] += 1;
        }
    }

    println!("\n=== Accuracy per Language ===\n");
    for (i, class) in classes.iter().enumerate() {
        if total_per_class[i] > 0 {
            let accuracy = (correct_per_class[i] as f32 / total_per_class[i] as f32) * 100.0;
            println!(
                "{}: {:.1}% ({}/{})",
                class, accuracy, correct_per_class[i], total_per_class[i]
            );
        } else {
            println!("{}: no samples in test set", class);
        }
    }

    // Print overall accuracy
    let total_correct: usize = correct_per_class.iter().sum();
    let total: usize = total_per_class.iter().sum();
    let overall_accuracy = (total_correct as f32 / total as f32) * 100.0;
    println!("\nOverall Accuracy: {:.1}%\n", overall_accuracy);

    Ok(())
}
