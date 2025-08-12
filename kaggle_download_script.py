# =====================================================================================
# KAGGLE DATASET DOWNLOAD AND SETUP SCRIPT
# Amazon Reviews Multi Dataset Download and Preparation
# =====================================================================================

import os
import sys
import zipfile
import json
import pandas as pd
from pathlib import Path
import subprocess
import requests
from urllib.parse import urlparse


# Install required packages if not already installed
def install_required_packages():
    """Install necessary packages for dataset download and processing"""
    required_packages = [
        'kaggle',
        'pandas',
        'requests',
        'zipfile36'  # for Python < 3.6 compatibility
    ]

    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package} already installed")
        except ImportError:
            print(f"📦 Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])


def setup_kaggle_api():
    """Setup Kaggle API credentials"""
    print("=" * 80)
    print("KAGGLE API SETUP")
    print("=" * 80)

    # Check if kaggle.json exists
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_json = kaggle_dir / 'kaggle.json'

    if not kaggle_json.exists():
        print("❌ Kaggle API credentials not found!")
        print("\n🔧 SETUP INSTRUCTIONS:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Scroll down to 'API' section")
        print("3. Click 'Create New API Token'")
        print("4. Download kaggle.json file")
        print(f"5. Place it in: {kaggle_dir}")
        print("\n📋 OR manually create kaggle.json with your credentials:")

        # Prompt for manual credential entry
        username = input("Enter your Kaggle username: ").strip()
        key = input("Enter your Kaggle API key: ").strip()

        if username and key:
            # Create .kaggle directory if it doesn't exist
            kaggle_dir.mkdir(exist_ok=True)

            # Create kaggle.json
            credentials = {"username": username, "key": key}
            with open(kaggle_json, 'w') as f:
                json.dump(credentials, f)

            # Set correct permissions (Unix/Linux/Mac)
            if os.name != 'nt':  # Not Windows
                os.chmod(kaggle_json, 0o600)

            print(f"✅ Kaggle credentials saved to {kaggle_json}")
        else:
            print("❌ Invalid credentials provided. Please try again.")
            return False
    else:
        print(f"✅ Kaggle credentials found at {kaggle_json}")

    # Test Kaggle API
    try:
        import kaggle
        kaggle.api.authenticate()
        print("✅ Kaggle API authentication successful!")
        return True
    except Exception as e:
        print(f"❌ Kaggle API authentication failed: {e}")
        return False


def download_amazon_reviews_dataset():
    """Download the Amazon Reviews Multi dataset from Kaggle"""
    print("=" * 80)
    print("DOWNLOADING AMAZON REVIEWS MULTI DATASET")
    print("=" * 80)

    try:
        import kaggle

        # Dataset identifier for Amazon Reviews Multi
        dataset_name = "mexwell/amazon-reviews-multi"

        # Create data directory
        data_dir = Path("data")
        data_dir.mkdir(exist_ok=True)

        print(f"📥 Downloading dataset: {dataset_name}")
        print(f"📁 Download location: {data_dir.absolute()}")

        # Download dataset
        kaggle.api.dataset_download_files(
            dataset_name,
            path=str(data_dir),
            unzip=True
        )

        print("✅ Dataset downloaded successfully!")

        # List downloaded files
        downloaded_files = list(data_dir.glob("*"))
        print(f"\n📋 Downloaded files:")
        for file in downloaded_files:
            file_size = file.stat().st_size / (1024 * 1024)  # Size in MB
            print(f"  • {file.name} ({file_size:.1f} MB)")

        return str(data_dir)

    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        print("\n🔄 ALTERNATIVE DOWNLOAD METHODS:")
        print("1. Manual download from: https://www.kaggle.com/datasets/mexwell/amazon-reviews-multi")
        print("2. Use alternative datasets listed below")
        return None


def download_alternative_datasets():
    """Download alternative large text datasets if primary fails"""
    print("=" * 80)
    print("ALTERNATIVE DATASET OPTIONS")
    print("=" * 80)

    alternative_datasets = [
        {
            "name": "bittlingmayer/amazonreviews",
            "description": "Amazon Reviews for Sentiment Analysis (3.6M reviews)",
            "size": "~650MB"
        },
        {
            "name": "kritanjalijain/amazon-reviews",
            "description": "Amazon reviews (34M reviews)",
            "size": "~2GB"
        },
        {
            "name": "crawford/20-newsgroups",
            "description": "20 Newsgroups dataset (~18k documents)",
            "size": "~14MB"
        },
        {
            "name": "danielihenacho/amazon-reviews-dataset",
            "description": "Amazon Reviews Dataset for multiclass classification",
            "size": "~100MB"
        }
    ]

    print("📋 Available alternative datasets:")
    for i, dataset in enumerate(alternative_datasets, 1):
        print(f"{i}. {dataset['name']}")
        print(f"   Description: {dataset['description']}")
        print(f"   Size: {dataset['size']}")
        print()

    choice = input("Enter dataset number to download (1-4), or 'skip' to continue: ").strip()

    if choice.isdigit() and 1 <= int(choice) <= len(alternative_datasets):
        selected_dataset = alternative_datasets[int(choice) - 1]

        try:
            import kaggle
            data_dir = Path("data")
            data_dir.mkdir(exist_ok=True)

            print(f"📥 Downloading {selected_dataset['name']}...")
            kaggle.api.dataset_download_files(
                selected_dataset['name'],
                path=str(data_dir),
                unzip=True
            )
            print("✅ Alternative dataset downloaded successfully!")
            return str(data_dir)

        except Exception as e:
            print(f"❌ Error downloading alternative dataset: {e}")

    return None


def prepare_dataset_for_pyspark(data_dir):
    """Prepare the downloaded dataset for PySpark processing"""
    print("=" * 80)
    print("DATASET PREPARATION FOR PYSPARK")
    print("=" * 80)

    data_path = Path(data_dir)

    # Look for common file formats
    json_files = list(data_path.glob("*.json"))
    csv_files = list(data_path.glob("*.csv"))
    parquet_files = list(data_path.glob("*.parquet"))
    txt_files = list(data_path.glob("*.txt"))

    print("📁 Found files:")
    all_files = json_files + csv_files + parquet_files + txt_files
    for file in all_files:
        file_size = file.stat().st_size / (1024 * 1024)  # Size in MB
        print(f"  • {file.name} ({file_size:.1f} MB)")

    # Determine the best file to use
    if json_files:
        primary_file = json_files[0]
        file_format = "json"
    elif csv_files:
        primary_file = csv_files[0]
        file_format = "csv"
    elif parquet_files:
        primary_file = parquet_files[0]
        file_format = "parquet"
    elif txt_files:
        primary_file = txt_files[0]
        file_format = "txt"
    else:
        print("❌ No suitable data files found!")
        return None, None

    print(f"\n🎯 Selected primary file: {primary_file.name} (format: {file_format})")

    # Convert to optimal format for PySpark if needed
    optimized_file = prepare_optimal_format(primary_file, file_format)

    return str(optimized_file), file_format


def prepare_optimal_format(file_path, file_format):
    """Convert dataset to optimal format for PySpark processing"""
    print(f"\n🔄 Preparing {file_format} file for optimal PySpark processing...")

    try:
        if file_format == "csv":
            # Read a sample to understand structure
            df_sample = pd.read_csv(file_path, nrows=1000)
            print(f"📊 CSV structure preview:")
            print(f"   Columns: {list(df_sample.columns)}")
            print(f"   Shape: {df_sample.shape}")

            # Check if it has the required columns for our analysis
            required_cols = ['review_body', 'review_title', 'stars', 'product_category']
            available_cols = list(df_sample.columns)

            # Map common column names
            column_mapping = {
                'reviewText': 'review_body',
                'summary': 'review_title',
                'overall': 'stars',
                'rating': 'stars',
                'category': 'product_category',
                'main_cat': 'product_category',
                'text': 'review_body',
                'label': 'product_category'
            }

            # Apply column mapping if needed
            df_sample.rename(columns=column_mapping, inplace=True)

            # Save mapping info
            mapping_file = file_path.parent / "column_mapping.json"
            with open(mapping_file, 'w') as f:
                json.dump(column_mapping, f, indent=2)

            print(f"✅ Column mapping saved to {mapping_file}")

        elif file_format == "json":
            # Handle JSON files
            with open(file_path, 'r') as f:
                # Try to read first few lines to understand structure
                sample_lines = [f.readline() for _ in range(5)]

            print("📊 JSON structure preview:")
            for i, line in enumerate(sample_lines[:2]):
                if line.strip():
                    try:
                        data = json.loads(line.strip())
                        print(f"   Line {i + 1} keys: {list(data.keys())}")
                    except:
                        print(f"   Line {i + 1}: {line[:100]}...")

        print(f"✅ File {file_path.name} is ready for PySpark processing")
        return file_path

    except Exception as e:
        print(f"⚠️  Warning during file preparation: {e}")
        print("   File will be used as-is")
        return file_path


def create_pyspark_data_loader(file_path, file_format):
    """Generate PySpark code for loading the specific dataset"""
    print("=" * 80)
    print("GENERATING PYSPARK DATA LOADER")
    print("=" * 80)

    loader_code = f'''
# =====================================================================================
# CUSTOM DATASET LOADER FOR YOUR DOWNLOADED DATA
# Generated automatically for: {Path(file_path).name}
# =====================================================================================

def load_downloaded_dataset(spark, file_path="{file_path}"):
    """
    Load the downloaded Amazon Reviews dataset
    File format: {file_format}
    """
    try:'''

    if file_format == "json":
        loader_code += '''
        # Load JSON file
        df = spark.read.option("multiline", "true").json(file_path)

        # Handle potential schema variations
        if "reviewText" in df.columns:
            df = df.withColumnRenamed("reviewText", "review_body")
        if "summary" in df.columns:
            df = df.withColumnRenamed("summary", "review_title")
        if "overall" in df.columns:
            df = df.withColumnRenamed("overall", "stars")
        if "main_cat" in df.columns:
            df = df.withColumnRenamed("main_cat", "product_category")
        '''

    elif file_format == "csv":
        loader_code += '''
        # Load CSV file with header
        df = spark.read.option("header", "true").option("inferSchema", "true").csv(file_path)

        # Apply column mapping from preparation step
        mapping_file = Path(file_path).parent / "column_mapping.json"
        if mapping_file.exists():
            import json
            with open(mapping_file, 'r') as f:
                column_mapping = json.load(f)

            for old_col, new_col in column_mapping.items():
                if old_col in df.columns:
                    df = df.withColumnRenamed(old_col, new_col)
        '''

    elif file_format == "parquet":
        loader_code += '''
        # Load Parquet file (optimal for Spark)
        df = spark.read.parquet(file_path)
        '''

    loader_code += f'''

        # Ensure required columns exist
        required_columns = ["review_body", "review_title", "stars", "product_category"]
        available_columns = df.columns

        print(f"📊 Dataset loaded successfully!")
        print(f"   File: {Path(file_path).name}")
        print(f"   Records: {{df.count():,}}")
        print(f"   Columns: {{len(df.columns)}}")
        print(f"   Available columns: {{available_columns}}")

        # Check for required columns
        missing_columns = [col for col in required_columns if col not in available_columns]
        if missing_columns:
            print(f"⚠️  Missing columns: {{missing_columns}}")
            print("   The main pipeline will adapt automatically")

        return df

    except Exception as e:
        print(f"❌ Error loading dataset: {{e}}")
        print("   Falling back to sample dataset generation...")
        return create_sample_dataset(spark)

# Update the main pipeline to use this loader
def load_amazon_reviews_dataset(spark, file_path=None):
    """Updated loader that uses downloaded data"""
    if file_path is None:
        file_path = "{file_path}"

    if Path(file_path).exists():
        return load_downloaded_dataset(spark, file_path)
    else:
        print(f"⚠️  Downloaded dataset not found at {{file_path}}")
        print("   Using sample dataset for demonstration...")
        return create_sample_dataset(spark)
'''

    # Save the loader code
    loader_file = Path(file_path).parent / "pyspark_data_loader.py"
    with open(loader_file, 'w') as f:
        f.write(loader_code)

    print(f"✅ PySpark data loader generated: {loader_file}")
    print("📋 Integration instructions:")
    print("   1. Copy the load_downloaded_dataset function to your main script")
    print("   2. Replace the load_amazon_reviews_dataset function call")
    print("   3. Ensure the file path is correct in your environment")

    return str(loader_file)


def verify_dataset_quality(file_path, file_format):
    """Verify the quality and suitability of the downloaded dataset"""
    print("=" * 80)
    print("DATASET QUALITY VERIFICATION")
    print("=" * 80)

    try:
        if file_format == "csv":
            # Read sample for analysis
            df = pd.read_csv(file_path, nrows=10000)  # Sample for speed

        elif file_format == "json":
            # Read JSON lines
            import json
            data = []
            with open(file_path, 'r') as f:
                for i, line in enumerate(f):
                    if i >= 10000:  # Limit sample size
                        break
                    try:
                        data.append(json.loads(line.strip()))
                    except:
                        continue
            df = pd.DataFrame(data)

        else:
            print(f"⚠️  Cannot verify {file_format} format automatically")
            return True

        # Quality checks
        print(f"📊 Dataset Quality Analysis:")
        print(f"   Sample size: {len(df):,} records")
        print(f"   Total columns: {len(df.columns)}")
        print(f"   Memory usage: {df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")

        # Check for text columns
        text_columns = [col for col in df.columns if df[col].dtype == 'object']
        print(f"   Text columns: {len(text_columns)}")

        # Check for potential label columns
        categorical_columns = []
        for col in text_columns:
            unique_values = df[col].nunique()
            if 2 <= unique_values <= 50:  # Potential categorical column
                categorical_columns.append((col, unique_values))

        print(f"   Potential label columns:")
        for col, unique_count in categorical_columns:
            print(f"     • {col}: {unique_count} unique values")

        # Check dataset size
        file_size_mb = Path(file_path).stat().st_size / (1024 * 1024)
        print(f"   File size: {file_size_mb:.1f} MB")

        if file_size_mb >= 300:
            print("   ✅ Meets size requirement (300MB-1GB)")
        else:
            print("   ⚠️  Below 300MB requirement, but still usable")

        # Check for completeness
        missing_data = df.isnull().sum()
        high_missing_cols = missing_data[missing_data > len(df) * 0.5]

        if len(high_missing_cols) > 0:
            print(f"   ⚠️  High missing data in: {list(high_missing_cols.index)}")
        else:
            print("   ✅ Good data completeness")

        return True

    except Exception as e:
        print(f"⚠️  Could not verify dataset quality: {e}")
        print("   Dataset will be processed as-is")
        return True


def main_download_pipeline():
    """Main pipeline for downloading and setting up the dataset"""
    print("🚀 KAGGLE DATASET DOWNLOAD AND SETUP PIPELINE")
    print("=" * 100)

    # Step 1: Install required packages
    print("\nSTEP 1: INSTALLING REQUIRED PACKAGES")
    install_required_packages()

    # Step 2: Setup Kaggle API
    print(f"\nSTEP 2: KAGGLE API SETUP")
    if not setup_kaggle_api():
        print("❌ Cannot proceed without Kaggle API setup")
        return None

    # Step 3: Download primary dataset
    print(f"\nSTEP 3: DOWNLOADING PRIMARY DATASET")
    data_dir = download_amazon_reviews_dataset()

    # Step 4: Try alternative if primary fails
    if not data_dir:
        print(f"\nSTEP 4: TRYING ALTERNATIVE DATASETS")
        data_dir = download_alternative_datasets()

    if not data_dir:
        print("❌ No dataset could be downloaded")
        print("📋 Manual download instructions:")
        print("1. Go to https://www.kaggle.com/datasets/mexwell/amazon-reviews-multi")
        print("2. Download manually and extract to 'data' folder")
        print("3. Run the PySpark script with the downloaded data")
        return None

    # Step 5: Prepare dataset
    print(f"\nSTEP 5: DATASET PREPARATION")
    file_path, file_format = prepare_dataset_for_pyspark(data_dir)

    if not file_path:
        print("❌ Could not prepare dataset")
        return None

    # Step 6: Generate PySpark loader
    print(f"\nSTEP 6: GENERATING PYSPARK LOADER")
    loader_file = create_pyspark_data_loader(file_path, file_format)

    # Step 7: Verify dataset quality
    print(f"\nSTEP 7: DATASET QUALITY VERIFICATION")
    verify_dataset_quality(file_path, file_format)

    print("\n" + "=" * 100)
    print("✅ DATASET DOWNLOAD AND SETUP COMPLETED!")
    print("=" * 100)

    print(f"\n📁 DATA LOCATION: {Path(data_dir).absolute()}")
    print(f"📄 PRIMARY FILE: {Path(file_path).name}")
    print(f"🔧 LOADER SCRIPT: {loader_file}")

    print(f"\n🚀 NEXT STEPS:")
    print("1. Review the generated PySpark loader script")
    print("2. Integrate the loader into your main PySpark script")
    print("3. Run the complete ML pipeline with your downloaded data")
    print("4. Adjust preprocessing steps if needed based on your specific dataset")

    return {
        'data_directory': data_dir,
        'primary_file': file_path,
        'file_format': file_format,
        'loader_script': loader_file
    }


if __name__ == "__main__":
    # Run the complete download pipeline
    result = main_download_pipeline()

    if result:
        print(f"\n🎉 Success! Your dataset is ready for PySpark processing.")
        print(f"📊 You can now run the main ML pipeline with real data!")
    else:
        print(f"\n❌ Setup incomplete. Please follow manual download instructions.")


# =====================================================================================
# ALTERNATIVE: DIRECT DATASET URLS (If Kaggle API fails)
# =====================================================================================

def download_from_direct_urls():
    """Alternative download method using direct URLs"""
    print("📥 ALTERNATIVE: DIRECT DOWNLOAD METHOD")
    print("=" * 60)

    # List of direct download URLs for backup
    direct_urls = [
        {
            "name": "Small Amazon Reviews Sample",
            "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/00462/",
            "description": "UCI ML Repository - Amazon reviews",
            "size": "~50MB"
        },
        {
            "name": "20 Newsgroups Dataset",
            "url": "http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz",
            "description": "Classic text classification dataset",
            "size": "~14MB"
        }
    ]

    print("📋 Available direct download options:")
    for i, dataset in enumerate(direct_urls, 1):
        print(f"{i}. {dataset['name']}")
        print(f"   URL: {dataset['url']}")
        print(f"   Size: {dataset['size']}")
        print(f"   Description: {dataset['description']}")
        print()

    print("💡 To use direct download:")
    print("1. Choose a dataset from above")
    print("2. Download manually to 'data' folder")
    print("3. Extract if compressed")
    print("4. Run the PySpark script")

    return direct_urls


# Add this to your main script for seamless integration
def integrated_dataset_loader(spark):
    """Integrated loader that tries multiple sources"""

    # Try 1: Use downloaded Kaggle data
    kaggle_data_path = Path("data")
    if kaggle_data_path.exists():
        json_files = list(kaggle_data_path.glob("*.json"))
        csv_files = list(kaggle_data_path.glob("*.csv"))

        if json_files or csv_files:
            primary_file = json_files[0] if json_files else csv_files[0]
            print(f"✅ Using downloaded dataset: {primary_file.name}")
            return load_downloaded_dataset(spark, str(primary_file))

    # Try 2: Generate sample data
    print("⚠️  No downloaded dataset found, generating sample data...")
    return create_sample_dataset(spark)


print("📋 KAGGLE DOWNLOAD SCRIPT READY!")
print("🚀 Run main_download_pipeline() to start downloading your dataset")
print("💡 This script will handle everything automatically!")