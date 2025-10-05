use burn::data::dataset::{transform::PartialDataset, Dataset, InMemDataset};

use crate::data::load_names;

type DbPedia = InMemDataset<NameItem>;
type PartialData = PartialDataset<DbPedia, NameItem>;

#[derive(Clone, Debug)]
pub struct NameItem {
    pub label: String,
    pub data: String,
}
pub struct NamesDataset {
    data: PartialData,
}

impl NamesDataset {
    pub fn test() -> Self {
        Self::new("valid")
    }

    pub fn train() -> Self {
        Self::new("train")
    }

    pub fn new(split: &str) -> Self {
        let names_data = load_names("data/names").unwrap();

        let names = names_data
            .iter()
            .map(|f| {
                // let label_value = *label_to_idx.get(&f.label).unwrap();
                NameItem {
                    label: f.label.clone(),
                    data: f.data.clone(),
                }
            })
            .collect::<Vec<_>>();
        let dataset: DbPedia = InMemDataset::new(names);
        let len = dataset.len();
        let data_split = match split {
            "train" => PartialData::new(dataset, 0, len * 8 / 10), // Get first 80% dataset
            "valid" => PartialData::new(dataset, len * 8 / 10, len), // Take remaining 20%
            _ => panic!("Invalid split type"),
        };

        NamesDataset { data: data_split }
    }
}

impl Dataset<NameItem> for NamesDataset {
    fn len(&self) -> usize {
        self.data.len()
    }

    fn get(&self, index: usize) -> Option<NameItem> {
        self.data.get(index).clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_data_set() {
        let train_data = NamesDataset::train();
        assert_eq!(train_data.len(), 16059);

        let valid_data = NamesDataset::test();
        assert_eq!(valid_data.len(), 4015);
    }
}
