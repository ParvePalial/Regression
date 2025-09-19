import sys
import os
from icrawler.builtin import GoogleImageCrawler

def download_images(query, num_images):
    save_dir = os.path.join("downloads", query)
    os.makedirs(save_dir, exist_ok=True)

    google_crawler = GoogleImageCrawler(storage={"root_dir": save_dir})
    google_crawler.crawl(keyword=query, max_num=num_images)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python googlepyimage.py <search_query> <num_images>")
        sys.exit(1)

    query = sys.argv[1]
    num_images = int(sys.argv[2])

    download_images(query, num_images)
    print(f"Downloaded {num_images} images for '{query}' in downloads/{query}/")

