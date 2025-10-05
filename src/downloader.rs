//https://download.pytorch.org/tutorial/data.zip

use std::{fs, path::Path};

use downloader::{Download, Downloader};

pub struct DataDownloader {
    url: String,
}

impl DataDownloader {
    pub fn new() -> Self {
        DataDownloader {
            url: "https://download.pytorch.org/tutorial/data.zip".to_string(),
        }
    }

    pub fn download(&self) {
        let path = Path::new("data.zip");
        if path.exists() {
            println!("data.zip already exists, skipping download.");
            return;
        }
        let data = Download::new(&self.url);
        let mut downloader = Downloader::builder()
            .download_folder(Path::new("."))
            .build()
            .unwrap();
        downloader.download(&[data]).unwrap();

        println!("Downloading data from {}", self.url);
    }

    pub fn extract(&self) {
        let file = std::fs::File::open("data.zip").expect("file open failed");
        let mut archive = zip::ZipArchive::new(file).expect("zip archive creation failed");
        archive.extract(".").expect("extraction failed");
        fs::remove_file("data.zip").expect("failed to remove zip file");

        println!("Extracted data to current directory");
    }
}
