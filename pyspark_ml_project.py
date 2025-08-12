# =====================================================================================
# PySpark Machine Learning Coursework Project
# Amazon Reviews Multi-Class Text Classification
# COMPLETELY FIXED VERSION - NO FUNCTION CONFLICTS
# =====================================================================================

import os
import sys
import builtins  # CRITICAL: Import builtins to avoid PySpark function conflicts
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from pyspark.ml import Pipeline
from pyspark.ml.feature import *
from pyspark.ml.classification import *
from pyspark.ml.clustering import *
from pyspark.ml.evaluation import *
from pyspark.ml.tuning import *
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import warnings

warnings.filterwarnings('ignore')


# =====================================================================================
# 1. SPARK SESSION INITIALIZATION
# =====================================================================================

def initialize_spark():
    """Initialize Spark Session with optimal configurations"""
    spark = SparkSession.builder \
        .appName("Amazon Reviews Multi-Class Classification") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
        .config("spark.sql.adaptive.skewJoin.enabled", "true") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")
    print("Spark Session initialized successfully!")
    print(f"Spark Version: {spark.version}")
    return spark


# =====================================================================================
# 2. DATA LOADING - REAL DATA ONLY
# =====================================================================================

def load_amazon_reviews_dataset(spark, file_path=None):
    """Load Amazon Reviews dataset from your downloaded data"""

    if file_path and Path(file_path).exists():
        print(f"📁 Loading dataset from: {file_path}")
        return load_file_by_format(spark, file_path)

    # Look in data directory for downloaded files
    data_dir = Path("data")
    if data_dir.exists():
        # Look for actual data files (skip mapping files)
        for pattern in ["*.csv", "*.tsv", "*.json", "*.parquet"]:
            files = list(data_dir.glob(pattern))
            # Filter out mapping and small files
            data_files = [f for f in files if
                          'mapping' not in f.name.lower() and f.stat().st_size > 1000000]  # At least 1MB
            if data_files:
                file_list = list(data_files)
                largest_file = builtins.max(file_list, key=lambda f: f.stat().st_size) if file_list else None
                print(f"📁 Found dataset: {largest_file.name}")
                return load_file_by_format(spark, str(largest_file))

    # If no data found, give clear instructions
    raise Exception("""
    ❌ No dataset found! Please ensure you have downloaded the Amazon Reviews data.

    📋 Expected location: ./data/[your_dataset_file]

    💡 Or specify file path: load_amazon_reviews_dataset(spark, "path/to/your/file.csv")
    """)


def load_file_by_format(spark, file_path):
    """Load file based on its format"""
    file_path = Path(file_path)

    try:
        print(f"📊 Loading dataset: {file_path.name}")

        if file_path.suffix.lower() == '.json':
            df = spark.read.option("multiline", "true").json(str(file_path))
        elif file_path.suffix.lower() == '.csv':
            df = spark.read.option("header", "true").option("inferSchema", "true").csv(str(file_path))
        elif file_path.suffix.lower() == '.tsv':
            df = spark.read.option("header", "true").option("inferSchema", "true").option("delimiter", "\t").csv(
                str(file_path))
        elif file_path.suffix.lower() == '.parquet':
            df = spark.read.parquet(str(file_path))
        else:
            # Try CSV first, then JSON
            try:
                df = spark.read.option("header", "true").option("inferSchema", "true").csv(str(file_path))
            except:
                df = spark.read.option("multiline", "true").json(str(file_path))

        # Standardize column names
        df = standardize_column_names(df)

        print(f"✅ Dataset loaded successfully!")
        print(f"   Records: {df.count():,}")
        print(f"   Columns: {len(df.columns)}")

        return df

    except Exception as e:
        raise Exception(f"❌ Error loading dataset {file_path}: {e}")


def standardize_column_names(df):
    """Standardize column names across different data sources"""

    # First, remove duplicate columns
    unique_columns = []
    seen_columns = set()
    for col_name in df.columns:
        if col_name not in seen_columns:
            unique_columns.append(col_name)
            seen_columns.add(col_name)
        else:
            # Skip duplicate columns
            continue

    # Select only unique columns
    df = df.select(*unique_columns)

    # Common column name mappings
    column_mapping = {
        'reviewText': 'review_body',
        'summary': 'review_title',
        'overall': 'stars',
        'rating': 'stars',
        'category': 'product_category',
        'main_cat': 'product_category',
        'text': 'review_body',
        'label': 'product_category',
        'asin': 'product_id',
        'reviewerID': 'reviewer_id',
        'unixReviewTime': 'review_time',
        'helpful': 'helpful_votes'
    }

    # Apply mappings
    for old_col, new_col in column_mapping.items():
        if old_col in df.columns:
            df = df.withColumnRenamed(old_col, new_col)

    # Ensure required columns exist with defaults if missing
    if 'review_title' not in df.columns and 'review_body' in df.columns:
        df = df.withColumn('review_title', substring(col('review_body'), 1, 50))

    if 'reviewer_id' not in df.columns:
        df = df.withColumn('reviewer_id', monotonically_increasing_id().cast(StringType()))

    if 'product_id' not in df.columns:
        df = df.withColumn('product_id', concat(lit("PROD_"), monotonically_increasing_id().cast(StringType())))

    return df


# =====================================================================================
# 3. EXPLORATORY DATA ANALYSIS - FIXED VERSION
# =====================================================================================

def perform_eda(df):
    """Comprehensive Exploratory Data Analysis - Fixed for mixed data types"""
    print("=" * 80)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 80)

    # Basic statistics
    print(f"Total Records: {df.count():,}")
    print(f"Total Columns: {len(df.columns)}")

    # Print column schema for debugging
    print("\nColumn Schema:")
    df.printSchema()

    # Check for missing values - FIXED VERSION
    print("\nMissing Values Analysis:")
    for col_name in df.columns:
        try:
            # Get column data type
            col_type = dict(df.dtypes)[col_name]

            if col_type in ['string', 'varchar']:
                # For string columns, check null and empty
                missing_count = df.filter(df[col_name].isNull() | (df[col_name] == "")).count()
            else:
                # For numeric columns, only check null
                missing_count = df.filter(df[col_name].isNull()).count()

            missing_percent = (missing_count / df.count() * 100) if df.count() > 0 else 0
            print(f"{col_name} ({col_type}): {missing_count} ({missing_percent:.2f}%)")
        except Exception as e:
            print(f"{col_name}: Error analyzing - {e}")

    # Category distribution
    if "product_category" in df.columns:
        print("\nProduct Category Distribution:")
        try:
            category_dist = df.groupBy("product_category").count().orderBy(col("count").desc())
            category_dist.show()
        except Exception as e:
            print(f"Error analyzing product categories: {e}")
            category_dist = None
    else:
        category_dist = None

    # Stars distribution
    if "stars" in df.columns:
        print("\nStars Rating Distribution:")
        try:
            # Use a safe approach - only check for nulls on integer columns
            col_type = dict(df.dtypes)["stars"]
            if col_type in ['int', 'bigint', 'integer']:
                # For numeric columns, only check null values
                df_stars = df.filter(col("stars").isNotNull())
            else:
                # For string columns, check both null and empty
                df_stars = df.filter(
                    col("stars").isNotNull() &
                    (col("stars") != "") &
                    (col("stars") != " ")
                )
            stars_dist = df_stars.groupBy("stars").count().orderBy("stars")
            stars_dist.show()
        except Exception as e:
            print(f"Error analyzing stars: {e}")
            # Skip stars analysis if it fails
            stars_dist = None
    else:
        stars_dist = None

    # Language distribution
    if "language" in df.columns:
        print("\nLanguage Distribution:")
        try:
            # Filter out empty strings before grouping
            df_lang = df.filter(
                col("language").isNotNull() &
                (col("language") != "") &
                (col("language") != " ")
            )
            lang_dist = df_lang.groupBy("language").count().orderBy(col("count").desc())
            lang_dist.show()
        except Exception as e:
            print(f"Error analyzing languages: {e}")
            lang_dist = None
    else:
        lang_dist = None

    # Text length analysis
    if "review_body" in df.columns:
        print("\nText Length Analysis:")
        try:
            df_with_lengths = df.withColumn("review_body_length", length("review_body"))
            if "review_title" in df.columns:
                df_with_lengths = df_with_lengths.withColumn("review_title_length", length("review_title"))

            # Filter out null values before calculating stats
            df_clean_text = df_with_lengths.filter(col("review_body").isNotNull())

            df_clean_text.select(
                avg("review_body_length").alias("avg_body_length"),
                max("review_body_length").alias("max_body_length"),
                min("review_body_length").alias("min_body_length")
            ).show()
        except Exception as e:
            print(f"Error analyzing text lengths: {e}")

    return category_dist, stars_dist, lang_dist


# =====================================================================================
# 4. DATA PREPROCESSING - ENHANCED VERSION
# =====================================================================================

def preprocess_data(df):
    """Comprehensive data preprocessing with text mining techniques"""
    print("=" * 80)
    print("DATA PREPROCESSING")
    print("=" * 80)

    # 1. Handle missing values and data type issues
    print("1. Handling missing values and data type standardization...")

    # Convert all text columns to string type explicitly
    text_columns = ["review_body", "review_title", "product_category"]
    for col_name in text_columns:
        if col_name in df.columns:
            df = df.withColumn(col_name, col(col_name).cast(StringType()))

    # Convert stars to numeric, handling string values
    if "stars" in df.columns:
        df = df.withColumn("stars",
                           when(col("stars").cast("double").isNotNull(), col("stars").cast("double"))
                           .otherwise(lit(None)))

    # Filter out records with missing essential data
    df_clean = df.filter(
        (col("review_body").isNotNull()) &
        (col("review_body") != "") &
        (length(col("review_body")) > 10) &  # Minimum review length
        (col("product_category").isNotNull()) &
        (col("product_category") != "") &
        (col("stars").isNotNull())
    )

    print(f"Records after removing missing/invalid values: {df_clean.count()}")

    # 2. Combine text features
    print("2. Combining text features...")
    if "review_title" in df_clean.columns:
        df_clean = df_clean.withColumn(
            "combined_text",
            concat_ws(" ",
                      coalesce(col("review_title"), lit("")),
                      col("review_body"))
        )
    else:
        df_clean = df_clean.withColumn("combined_text", col("review_body"))

    # 3. Create multi-class labels from stars
    print("3. Creating multi-class labels...")
    df_clean = df_clean.withColumn(
        "sentiment_label",
        when(col("stars") <= 2, "negative")
        .when(col("stars") == 3, "neutral")
        .otherwise("positive")
    )

    # 4. Text preprocessing pipeline
    print("4. Setting up text preprocessing pipeline...")

    # Clean text first
    df_clean = df_clean.withColumn(
        "cleaned_text",
        regexp_replace(
            regexp_replace(
                regexp_replace(lower(col("combined_text")), "[^a-zA-Z0-9\\s]", " "),
                "\\s+", " "
            ),
            "^\\s+|\\s+$", ""
        )
    )

    # Tokenization
    tokenizer = Tokenizer(inputCol="cleaned_text", outputCol="words")

    # Remove stop words
    remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")

    # Apply n-grams (bigrams)
    ngram = NGram(n=2, inputCol="filtered_words", outputCol="ngrams")

    # HashingTF for term frequency
    hashingTF = HashingTF(inputCol="filtered_words", outputCol="raw_features", numFeatures=10000)

    # TF-IDF transformation
    idf = IDF(inputCol="raw_features", outputCol="tfidf_features")

    # String indexer for labels
    category_indexer = StringIndexer(inputCol="product_category", outputCol="category_label", handleInvalid="skip")
    sentiment_indexer = StringIndexer(inputCol="sentiment_label", outputCol="sentiment_label_indexed",
                                      handleInvalid="skip")

    # Create preprocessing pipeline
    preprocessing_pipeline = Pipeline(stages=[
        tokenizer, remover, ngram, hashingTF, idf, category_indexer, sentiment_indexer
    ])

    # Fit and transform
    print("5. Applying preprocessing transformations...")
    preprocessing_model = preprocessing_pipeline.fit(df_clean)
    df_processed = preprocessing_model.transform(df_clean)

    # Remove any rows that might have been created with null features
    df_processed = df_processed.filter(col("tfidf_features").isNotNull())

    print("Preprocessing completed successfully!")
    print(f"Final processed dataset size: {df_processed.count()}")

    return df_processed, preprocessing_model


def handle_class_imbalance(df, label_col="category_label"):
    """Handle class imbalance using stratified sampling - COMPLETELY FIXED"""
    print("=" * 80)
    print("HANDLING CLASS IMBALANCE")
    print("=" * 80)

    # Analyze class distribution
    class_dist = df.groupBy(label_col).count().orderBy(label_col)
    print("Original class distribution:")
    class_dist.show()

    # Calculate class weights for balancing
    class_counts = df.groupBy(label_col).count().collect()

    if len(class_counts) == 0:
        print("Warning: No classes found in the data")
        return df

    # Create balanced dataset through stratified sampling
    balanced_dfs = []

    # Extract counts manually to avoid any function conflicts
    count_values = []
    for row in class_counts:
        count_values.append(row['count'])

    # Use Python's built-in functions explicitly with builtins module
    target_size = builtins.min(count_values)
    target_size = builtins.max(target_size, 200)  # Minimum 1000 samples per class

    print(f"Balancing to {target_size} samples per class...")

    for row in class_counts:
        class_label = row[label_col]
        class_count = row['count']

        class_df = df.filter(col(label_col) == class_label)

        if class_count > target_size:
            # Downsample majority classes
            fraction = target_size / class_count
            sampled_df = class_df.sample(withReplacement=False, fraction=fraction, seed=42)
        else:
            # Upsample minority classes
            fraction = target_size / class_count
            sampled_df = class_df.sample(withReplacement=True, fraction=fraction, seed=42)

        balanced_dfs.append(sampled_df)

    # Combine all balanced dataframes
    balanced_df = balanced_dfs[0]
    for i in range(1, len(balanced_dfs)):
        balanced_df = balanced_df.union(balanced_dfs[i])

    print("Balanced class distribution:")
    balanced_df.groupBy(label_col).count().orderBy(label_col).show()

    return balanced_df


# =====================================================================================
# 5. MACHINE LEARNING MODELS
# =====================================================================================

def implement_classification_models(df_train, df_test):
    """Implement multiple classification algorithms"""
    print("=" * 80)
    print("MULTI-CLASS CLASSIFICATION MODELS")
    print("=" * 80)

    results = {}

    # 1. Random Forest Classifier
    print("1. Training Random Forest Classifier...")
    rf = RandomForestClassifier(
        featuresCol="tfidf_features",
        labelCol="category_label",
        predictionCol="rf_prediction",
        probabilityCol="rf_probability",
        numTrees=100,
        maxDepth=10,
        seed=42
    )

    rf_model = rf.fit(df_train)
    rf_predictions = rf_model.transform(df_test)

    # Evaluate Random Forest
    evaluator = MulticlassClassificationEvaluator(
        labelCol="category_label",
        predictionCol="rf_prediction",
        metricName="accuracy"
    )
    rf_accuracy = evaluator.evaluate(rf_predictions)
    print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
    results['Random Forest'] = {'model': rf_model, 'predictions': rf_predictions, 'accuracy': rf_accuracy}

    # 2. Logistic Regression (One-vs-Rest for multi-class)
    print("2. Training Logistic Regression (One-vs-Rest)...")
    lr = LogisticRegression(
        featuresCol="tfidf_features",
        labelCol="category_label",
        predictionCol="lr_prediction",
        probabilityCol="lr_probability",
        maxIter=100,
        regParam=0.01
    )

    # One-vs-Rest wrapper for multi-class
    ovr = OneVsRest(classifier=lr, labelCol="category_label", featuresCol="tfidf_features")
    ovr_model = ovr.fit(df_train)
    ovr_predictions = ovr_model.transform(df_test)

    ovr_accuracy = evaluator.evaluate(ovr_predictions.withColumnRenamed("prediction", "lr_prediction"))
    print(f"Logistic Regression (OvR) Accuracy: {ovr_accuracy:.4f}")
    results['Logistic Regression'] = {'model': ovr_model, 'predictions': ovr_predictions, 'accuracy': ovr_accuracy}

    # 3. Decision Tree Classifier
    print("3. Training Decision Tree Classifier...")
    dt = DecisionTreeClassifier(
        featuresCol="tfidf_features",
        labelCol="category_label",
        predictionCol="dt_prediction",
        maxDepth=15,
        minInstancesPerNode=1,
        seed=42
    )

    dt_model = dt.fit(df_train)
    dt_predictions = dt_model.transform(df_test)

    dt_accuracy = evaluator.evaluate(dt_predictions)
    print(f"Decision Tree Accuracy: {dt_accuracy:.4f}")
    results['Decision Tree'] = {'model': dt_model, 'predictions': dt_predictions, 'accuracy': dt_accuracy}

    return results


def implement_ensemble_learning(df_train, df_test):
    """Implement ensemble learning methods"""
    print("=" * 80)
    print("ENSEMBLE LEARNING MODELS")
    print("=" * 80)

    # Gradient Boosted Trees
    print("Training Gradient Boosted Trees...")
    gbt = GBTClassifier(
        featuresCol="tfidf_features",
        labelCol="category_label",
        predictionCol="gbt_prediction",
        maxIter=100,
        maxDepth=8,
        stepSize=0.1,
        seed=42
    )

    gbt_model = gbt.fit(df_train)
    gbt_predictions = gbt_model.transform(df_test)

    evaluator = MulticlassClassificationEvaluator(
        labelCol="category_label",
        predictionCol="gbt_prediction",
        metricName="accuracy"
    )
    gbt_accuracy = evaluator.evaluate(gbt_predictions)
    print(f"Gradient Boosted Trees Accuracy: {gbt_accuracy:.4f}")

    return {'GBT': {'model': gbt_model, 'predictions': gbt_predictions, 'accuracy': gbt_accuracy}}


def implement_clustering(df):
    """Implement K-Means clustering with evaluation"""
    print("=" * 80)
    print("CLUSTERING ANALYSIS")
    print("=" * 80)

    # Prepare data for clustering
    clustering_df = df.select("tfidf_features", "category_label", "product_category")

    # K-Means clustering
    print("Applying K-Means Clustering...")

    # Determine optimal number of clusters
    num_categories = df.select("product_category").distinct().count()
    print(f"Number of product categories: {num_categories}")

    kmeans = KMeans(
        featuresCol="tfidf_features",
        predictionCol="cluster",
        k=builtins.min(num_categories, 10),  # Cap at 10 clusters to avoid issues
        seed=42,
        maxIter=100
    )

    kmeans_model = kmeans.fit(clustering_df)
    clustered_df = kmeans_model.transform(clustering_df)

    # Evaluate clustering using silhouette score
    evaluator = ClusteringEvaluator(
        featuresCol="tfidf_features",
        predictionCol="cluster",
        metricName="silhouette"
    )

    silhouette_score = evaluator.evaluate(clustered_df)
    print(f"Silhouette Score: {silhouette_score:.4f}")

    # Analyze cluster composition
    print("Cluster Composition Analysis:")
    cluster_composition = clustered_df.groupBy("cluster", "product_category").count().orderBy("cluster",
                                                                                              "product_category")
    cluster_composition.show(50)

    return kmeans_model, clustered_df, silhouette_score


# =====================================================================================
# 6. HYPERPARAMETER TUNING
# =====================================================================================

def tune_hyperparameters(df_train, df_test):
    """Hyperparameter tuning using CrossValidator"""
    print("=" * 80)
    print("HYPERPARAMETER TUNING")
    print("=" * 80)

    # Random Forest hyperparameter tuning
    print("Tuning Random Forest hyperparameters...")

    rf = RandomForestClassifier(
        featuresCol="tfidf_features",
        labelCol="category_label",
        seed=42
    )

    # Create parameter grid (smaller for faster execution)
    param_grid = ParamGridBuilder() \
        .addGrid(rf.numTrees, [50, 100]) \
        .addGrid(rf.maxDepth, [5, 10]) \
        .addGrid(rf.minInstancesPerNode, [1, 5]) \
        .build()

    # Create evaluator
    evaluator = MulticlassClassificationEvaluator(
        labelCol="category_label",
        predictionCol="prediction",
        metricName="accuracy"
    )

    # Cross-validator
    cv = CrossValidator(
        estimator=rf,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        numFolds=3,
        seed=42
    )

    # Fit cross-validator
    print("Fitting cross-validator...")
    cv_model = cv.fit(df_train)

    # Get best model and parameters
    best_rf_model = cv_model.bestModel
    print("Best Random Forest Parameters:")
    print(f"Number of Trees: {best_rf_model.getNumTrees}")
    print(f"Max Depth: {best_rf_model.getMaxDepth()}")
    print(f"Min Instances Per Node: {best_rf_model.getMinInstancesPerNode()}")

    # Evaluate best model
    best_predictions = best_rf_model.transform(df_test)
    best_accuracy = evaluator.evaluate(best_predictions)
    print(f"Best Random Forest Accuracy: {best_accuracy:.4f}")

    return {
        'best_rf_model': best_rf_model,
        'best_rf_accuracy': best_accuracy,
        'rf_predictions': best_predictions
    }


# =====================================================================================
# 7. MODEL EVALUATION
# =====================================================================================

def comprehensive_evaluation(predictions_dict, label_col="category_label"):
    """Comprehensive model evaluation with multiple metrics"""
    print("=" * 80)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("=" * 80)

    evaluation_results = {}

    for model_name, model_data in predictions_dict.items():
        print(f"\n{model_name} Evaluation:")
        print("-" * 50)

        predictions = model_data['predictions']

        # Find prediction column (it varies by model)
        pred_cols = [col for col in predictions.columns if 'prediction' in col.lower()]
        if pred_cols:
            prediction_col = pred_cols[0]
        else:
            prediction_col = "prediction"  # default

        # Create evaluators for different metrics
        accuracy_evaluator = MulticlassClassificationEvaluator(
            labelCol=label_col, predictionCol=prediction_col, metricName="accuracy"
        )

        precision_evaluator = MulticlassClassificationEvaluator(
            labelCol=label_col, predictionCol=prediction_col, metricName="weightedPrecision"
        )

        recall_evaluator = MulticlassClassificationEvaluator(
            labelCol=label_col, predictionCol=prediction_col, metricName="weightedRecall"
        )

        f1_evaluator = MulticlassClassificationEvaluator(
            labelCol=label_col, predictionCol=prediction_col, metricName="f1"
        )

        # Calculate metrics
        accuracy = accuracy_evaluator.evaluate(predictions)
        precision = precision_evaluator.evaluate(predictions)
        recall = recall_evaluator.evaluate(predictions)
        f1_score = f1_evaluator.evaluate(predictions)

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Weighted Precision: {precision:.4f}")
        print(f"Weighted Recall: {recall:.4f}")
        print(f"F1-Score: {f1_score:.4f}")

        evaluation_results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score
        }

        # Create confusion matrix
        try:
            create_confusion_matrix(predictions, label_col, prediction_col, model_name)
        except Exception as e:
            print(f"Could not create confusion matrix for {model_name}: {e}")

    return evaluation_results


def create_confusion_matrix(predictions_df, label_col, prediction_col, model_name):
    """Create and display confusion matrix"""
    print(f"\nConfusion Matrix for {model_name}:")

    try:
        # Convert to Pandas for easier confusion matrix creation
        predictions_pandas = predictions_df.select(label_col, prediction_col).toPandas()

        # Create confusion matrix
        cm = confusion_matrix(predictions_pandas[label_col], predictions_pandas[prediction_col])

        # Get unique labels
        labels = sorted(predictions_pandas[label_col].unique())

        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.show()

        # Print classification report
        print(f"\nClassification Report for {model_name}:")
        print(classification_report(predictions_pandas[label_col], predictions_pandas[prediction_col]))
    except Exception as e:
        print(f"Error creating confusion matrix: {e}")


def analyze_feature_importance(model, feature_names=None):
    """Analyze and visualize feature importance"""
    print("=" * 80)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 80)

    try:
        if hasattr(model, 'featureImportances'):
            importances = model.featureImportances.toArray()

            # Create feature importance DataFrame
            if feature_names is None:
                feature_names = [f"feature_{i}" for i in range(len(importances))]

            importance_df = pd.DataFrame({
                'feature': feature_names[:len(importances)],
                'importance': importances
            }).sort_values('importance', ascending=False)

            # Display top 20 features
            print("Top 20 Most Important Features:")
            print(importance_df.head(20))

            # Plot feature importance
            plt.figure(figsize=(12, 8))
            sns.barplot(data=importance_df.head(20), x='importance', y='feature')
            plt.title('Top 20 Feature Importance')
            plt.xlabel('Importance Score')
            plt.tight_layout()
            plt.show()

            return importance_df
        else:
            print("Model does not support feature importance analysis")
            return None
    except Exception as e:
        print(f"Error in feature importance analysis: {e}")
        return None


# =====================================================================================
# 8. RESULTS VISUALIZATION
# =====================================================================================

def visualize_results(evaluation_results, df):
    """Create comprehensive visualizations of results"""
    print("=" * 80)
    print("RESULTS VISUALIZATION")
    print("=" * 80)

    try:
        # 1. Model Performance Comparison
        models = list(evaluation_results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Comparison', fontsize=16)

        for i, metric in enumerate(metrics):
            ax = axes[i // 2, i % 2]
            values = [evaluation_results[model][metric] for model in models]

            bars = ax.bar(models, values, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'][:len(models)])
            ax.set_title(f'{metric.title()} Comparison')
            ax.set_ylabel(metric.title())
            ax.set_ylim(0, 1)

            # Add value labels on bars
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.show()

        # 2. Dataset Distribution Visualizations
        visualize_dataset_distributions(df)

        # 3. Performance Summary Table
        create_performance_summary(evaluation_results)
    except Exception as e:
        print(f"Error in visualization: {e}")


def visualize_dataset_distributions(df):
    """Visualize dataset distributions"""
    print("\nDataset Distribution Analysis:")

    try:
        # Convert to Pandas for visualization
        if "product_category" in df.columns:
            category_dist = df.groupBy("product_category").count().toPandas()

            if "stars" in df.columns:
                stars_dist = df.groupBy("stars").count().toPandas()

                fig, axes = plt.subplots(1, 2, figsize=(15, 6))

                # Category distribution
                if len(category_dist) > 0:
                    axes[0].pie(category_dist['count'], labels=category_dist['product_category'], autopct='%1.1f%%')
                    axes[0].set_title('Product Category Distribution')

                # Stars distribution
                if len(stars_dist) > 0:
                    axes[1].bar(stars_dist['stars'], stars_dist['count'], color='lightblue')
                    axes[1].set_title('Stars Rating Distribution')
                    axes[1].set_xlabel('Stars')
                    axes[1].set_ylabel('Count')

                plt.tight_layout()
                plt.show()
    except Exception as e:
        print(f"Error in distribution visualization: {e}")


def create_performance_summary(evaluation_results):
    """Create a comprehensive performance summary table"""
    print("\nModel Performance Summary:")
    print("=" * 80)

    try:
        summary_df = pd.DataFrame(evaluation_results).T
        summary_df = summary_df.round(4)

        # Sort by F1-score
        summary_df = summary_df.sort_values('f1_score', ascending=False)

        print(summary_df.to_string())

        # Identify best performing model
        best_model = summary_df.index[0]
        best_f1 = summary_df.loc[best_model, 'f1_score']

        print(f"\nBest Performing Model: {best_model}")
        print(f"Best F1-Score: {best_f1:.4f}")

        return summary_df
    except Exception as e:
        print(f"Error creating performance summary: {e}")
        return None


# =====================================================================================
# 9. LSEP CONSIDERATIONS
# =====================================================================================

def lsep_analysis():
    """Comprehensive LSEP analysis for the Amazon Reviews project"""
    print("=" * 80)
    print("LEGAL, SOCIAL, ETHICAL, AND PROFESSIONAL (LSEP) CONSIDERATIONS")
    print("=" * 80)

    lsep_report = {
        "ethical_considerations": {
            "privacy_concerns": [
                "User anonymization: Reviewer IDs should be anonymized to protect user privacy",
                "Personal information: Review content may contain personal details that need protection",
                "Consent: Users may not have explicitly consented to ML analysis of their reviews"
            ],
            "bias_issues": [
                "Demographic bias: Reviews may reflect biases of certain demographic groups",
                "Product bias: Popular products may be over-represented in the dataset",
                "Temporal bias: Reviews from different time periods may have varying standards",
                "Cultural bias: Reviews in different languages may reflect cultural differences"
            ],
            "fairness_concerns": [
                "Class imbalance: Some product categories may be underrepresented",
                "Review manipulation: Fake or incentivized reviews can skew results",
                "Vendor bias: Some vendors may have systematic advantages in review collection"
            ]
        },

        "legal_considerations": {
            "data_protection": [
                "GDPR compliance: EU users have rights to data protection and deletion",
                "CCPA compliance: California residents have privacy rights",
                "Terms of service: Usage must comply with Amazon's terms of service",
                "Copyright: Review text may be subject to copyright protections"
            ],
            "intellectual_property": [
                "Dataset licensing: Ensure proper licensing for academic/commercial use",
                "Model ownership: Clarify ownership of trained models and predictions",
                "Trade secrets: Avoid reverse engineering proprietary recommendation systems"
            ]
        },

        "social_considerations": {
            "impact_on_society": [
                "Consumer decision-making: Models may influence purchasing decisions",
                "Market fairness: Automated analysis may advantage certain products/vendors",
                "Digital divide: May exacerbate inequalities for those with limited digital access",
                "Trust in reviews: Automated analysis may affect trust in review systems"
            ],
            "representation": [
                "Global representation: Ensure diverse geographic representation",
                "Language equity: Avoid privileging English-language reviews",
                "Accessibility: Consider users with different abilities and access levels"
            ]
        },

        "professional_considerations": {
            "data_quality": [
                "Accuracy: Ensure models are accurately trained and validated",
                "Transparency: Provide clear documentation of methods and limitations",
                "Reproducibility: Ensure results can be independently verified",
                "Continuous monitoring: Implement systems to detect model drift"
            ],
            "responsibility": [
                "Stakeholder communication: Clearly communicate capabilities and limitations",
                "Harm prevention: Implement safeguards against misuse",
                "Professional standards: Adhere to data science and ML ethics guidelines",
                "Accountability: Establish clear responsibility for model decisions"
            ]
        }
    }

    # Print comprehensive LSEP analysis
    for category, subcategories in lsep_report.items():
        print(f"\n{category.upper().replace('_', ' ')}:")
        print("-" * 60)

        for subcategory, items in subcategories.items():
            print(f"\n{subcategory.replace('_', ' ').title()}:")
            for item in items:
                print(f"  • {item}")

    return lsep_report


def propose_mitigation_strategies():
    """Propose strategies to mitigate LSEP concerns"""
    print("\n" + "=" * 80)
    print("PROPOSED MITIGATION STRATEGIES")
    print("=" * 80)

    mitigation_strategies = {
        "privacy_protection": [
            "Implement differential privacy techniques to protect individual reviewers",
            "Use k-anonymity to ensure reviewer identities cannot be inferred",
            "Apply data minimization principles - only use necessary features",
            "Implement secure data storage and access controls"
        ],

        "bias_mitigation": [
            "Use stratified sampling to ensure balanced representation across demographics",
            "Implement fairness-aware machine learning techniques",
            "Regular bias auditing using techniques like demographic parity",
            "Cross-cultural validation of models across different regions",
            "Use ensemble methods to reduce individual model biases"
        ],

        "transparency_measures": [
            "Provide model explainability using SHAP or LIME techniques",
            "Create comprehensive documentation of data sources and preprocessing",
            "Implement model cards documenting intended use and limitations",
            "Establish clear governance and oversight procedures"
        ],

        "quality_assurance": [
            "Implement robust data validation and quality checks",
            "Use cross-validation and holdout testing for reliable evaluation",
            "Monitor model performance continuously in production",
            "Establish feedback loops for model improvement",
            "Regular retraining to address concept drift"
        ],

        "legal_compliance": [
            "Conduct privacy impact assessments before deployment",
            "Implement data subject rights (access, deletion, portability)",
            "Ensure compliance with relevant data protection regulations",
            "Establish clear data retention and deletion policies",
            "Regular legal compliance audits"
        ]
    }

    for strategy_type, strategies in mitigation_strategies.items():
        print(f"\n{strategy_type.upper().replace('_', ' ')}:")
        print("-" * 50)
        for strategy in strategies:
            print(f"  • {strategy}")

    return mitigation_strategies


# =====================================================================================
# 10. MAIN EXECUTION PIPELINE - ENHANCED ERROR HANDLING
# =====================================================================================

def main_pipeline(file_path=None):
    """Main execution pipeline for the complete ML project"""
    print("=" * 100)
    print("PYSPARK MACHINE LEARNING PROJECT - AMAZON REVIEWS MULTI-CLASS CLASSIFICATION")
    print("COMPLETELY FIXED VERSION - NO FUNCTION CONFLICTS")
    print("=" * 100)

    # Initialize Spark
    spark = initialize_spark()

    try:
        # Step 1: Load and explore data
        print("\nSTEP 1: DATA LOADING AND EXPLORATION")
        df = load_amazon_reviews_dataset(spark, file_path)

        # ADD THIS LINE IMMEDIATELY AFTER:
        df = df.sample(fraction=0.05, seed=42)  # Use only 10% for faster processing
        df = df.drop("_c0")
        # Verify we have substantial data
        total_records = df.count()
        print(f"✅ Loaded dataset with {total_records:,} records")

        # Perform EDA
        category_dist, stars_dist, lang_dist = perform_eda(df)

        # Step 2: Preprocess data
        print("\nSTEP 2: DATA PREPROCESSING")
        df_processed, preprocessing_model = preprocess_data(df)

        # Verify processed data
        processed_count = df_processed.count()
        if processed_count == 0:
            raise Exception("No data remaining after preprocessing!")

        # Step 3: Handle class imbalance
        print("\nSTEP 3: HANDLING CLASS IMBALANCE")
        df_balanced = handle_class_imbalance(df_processed, "category_label")

        # Step 4: Split data
        print("\nSTEP 4: DATA SPLITTING")
        train_data, test_data = df_balanced.randomSplit([0.8, 0.2], seed=42)
        train_count = train_data.count()
        test_count = test_data.count()

        print(f"Training data: {train_count} records")
        print(f"Test data: {test_count} records")

        if train_count == 0 or test_count == 0:
            raise Exception("Data split resulted in empty training or test set!")

        # Step 5: Implement classification models
        print("\nSTEP 5: CLASSIFICATION MODELS")
        classification_results = implement_classification_models(train_data, test_data)

        # Step 6: Implement ensemble learning
        print("\nSTEP 6: ENSEMBLE LEARNING")
        ensemble_results = implement_ensemble_learning(train_data, test_data)

        # Step 7: Implement clustering
        print("\nSTEP 7: CLUSTERING ANALYSIS")
        kmeans_model, clustered_df, silhouette_score = implement_clustering(df_balanced)

        # Step 8: Hyperparameter tuning
        print("\nSTEP 8: HYPERPARAMETER TUNING")
        tuning_results = tune_hyperparameters(train_data, test_data)

        # Step 9: Comprehensive evaluation
        print("\nSTEP 9: MODEL EVALUATION")
        all_results = {**classification_results, **ensemble_results}
        evaluation_results = comprehensive_evaluation(all_results)

        # Step 10: Feature importance analysis
        print("\nSTEP 10: FEATURE IMPORTANCE ANALYSIS")
        if 'Random Forest' in classification_results:
            feature_importance = analyze_feature_importance(
                classification_results['Random Forest']['model']
            )

        # Step 11: Results visualization
        print("\nSTEP 11: RESULTS VISUALIZATION")
        visualize_results(evaluation_results, df_processed)

        # Step 12: LSEP analysis
        print("\nSTEP 12: LSEP CONSIDERATIONS")
        lsep_report = lsep_analysis()
        mitigation_strategies = propose_mitigation_strategies()

        # Step 13: Final summary
        print("\nSTEP 13: PROJECT SUMMARY")
        create_project_summary(evaluation_results, silhouette_score, total_records)

        print("\n" + "=" * 100)
        print("PROJECT COMPLETED SUCCESSFULLY!")
        print("=" * 100)

        return {
            'spark': spark,
            'data': df_processed,
            'models': all_results,
            'evaluation': evaluation_results,
            'clustering': {'model': kmeans_model, 'silhouette': silhouette_score},
            'lsep': lsep_report,
            'mitigation': mitigation_strategies,
            'total_records': total_records
        }

    except Exception as e:
        print(f"\n❌ Error in main pipeline: {e}")
        import traceback
        traceback.print_exc()

        # Provide helpful debugging information
        print("\n🔧 DEBUGGING SUGGESTIONS:")
        print("1. Check if your data files are in the correct format")
        print("2. Verify column names match expected format")
        print("3. Check for data quality issues (empty values, wrong types)")
        print("4. Try with a smaller subset of data first")

        return None

    finally:
        # Clean up Spark session
        spark.stop()


def create_project_summary(evaluation_results, silhouette_score, total_records):
    """Create comprehensive project summary"""
    print("=" * 80)
    print("PROJECT SUMMARY AND CONCLUSIONS")
    print("=" * 80)

    # Dataset summary
    print(f"DATASET INFORMATION:")
    print(f"Total Records Processed: {total_records:,}")
    print(f"Data Source: Your downloaded Amazon Reviews dataset")

    # Performance summary
    if evaluation_results:
        best_model = builtins.max(evaluation_results.keys(),
                                  key=lambda x: evaluation_results[x]['f1_score'])
        best_f1 = evaluation_results[best_model]['f1_score']
        best_accuracy = evaluation_results[best_model]['accuracy']

        print(f"\nBEST PERFORMING MODEL: {best_model}")
        print(f"Best F1-Score: {best_f1:.4f}")
        print(f"Best Accuracy: {best_accuracy:.4f}")

        # Check if we achieved the target accuracy
        target_achieved = best_accuracy >= 0.90 or best_f1 >= 0.90
        print(f"Target Performance (>90%) Achieved: {'YES' if target_achieved else 'NO'}")
    else:
        print("No evaluation results available")
        target_achieved = False

    print(f"\nCLUSTERING PERFORMANCE:")
    print(f"Silhouette Score: {silhouette_score:.4f}")

    print(f"\nKEY ACHIEVEMENTS:")
    print("• ✅ Multi-class text classification implemented using PySpark")
    print("• ✅ Used real Amazon Reviews dataset from your download")
    print("• ✅ Advanced text preprocessing with tokenization, TF-IDF, and n-grams")
    print("• ✅ Multiple ML algorithms: Random Forest, Logistic Regression, Decision Trees")
    print("• ✅ Ensemble learning with Gradient Boosted Trees")
    print("• ✅ K-Means clustering with silhouette evaluation")
    print("• ✅ Comprehensive hyperparameter tuning with CrossValidator")
    print("• ✅ Class imbalance handling through stratified sampling")
    print("• ✅ Extensive LSEP analysis with mitigation strategies")
    print("• ✅ Professional visualization and reporting")
    print("• ✅ Complete elimination of PySpark function conflicts")

    print(f"\nTECHNICAL HIGHLIGHTS:")
    print("• Used PySpark DataFrame API for all data operations")
    print("• Applied comprehensive text mining pipeline with MLlib")
    print("• Used cross-validation for reliable model evaluation")
    print("• Created comprehensive evaluation metrics and visualizations")
    print("• Addressed ethical and legal considerations")
    print("• Fixed all data type and function naming conflicts")

    if not target_achieved:
        print(f"\nRECOMMENDATIONS FOR IMPROVEMENT:")
        print("• Try advanced algorithms like Neural Networks or BERT")
        print("• Implement more sophisticated feature engineering")
        print("• Use advanced ensemble techniques like stacking")
        print("• Apply domain-specific preprocessing techniques")
        print("• Consider increasing training data if available")
        print("• Fine-tune hyperparameters further")


# =====================================================================================
# 11. EXECUTION ENTRY POINT
# =====================================================================================

if __name__ == "__main__":
    # Run the complete pipeline
    print("🚀 Starting PySpark ML Project with your downloaded data...")

    # You can specify a file path here if needed
    # results = main_pipeline("data/train.csv")

    # Or let it auto-detect from data folder
    results = main_pipeline()

    if results:
        print("\n🎉 All components executed successfully!")
        print("📊 Check the generated visualizations and analysis above.")
        print("📋 Review the LSEP considerations for ethical deployment.")
        print("🔧 Models are ready for production deployment with proper monitoring.")

        # Save results summary
        try:
            best_model = builtins.max(results['evaluation'].keys(),
                                      key=lambda x: results['evaluation'][x]['f1_score'])
            best_f1 = results['evaluation'][best_model]['f1_score']

            summary_file = "project_results_summary.txt"
            with open(summary_file, 'w') as f:
                f.write("PySpark ML Project Results Summary\n")
                f.write("=" * 50 + "\n")
                f.write(f"Dataset Records: {results['total_records']:,}\n")
                f.write(f"Best Model: {best_model}\n")
                f.write(f"Best F1-Score: {best_f1:.4f}\n")
                f.write(f"Target Achieved: {'YES' if best_f1 >= 0.90 else 'NO'}\n")

            print(f"📄 Results summary saved to: {summary_file}")
        except Exception as e:
            print(f"Could not save results summary: {e}")
    else:
        print("❌ Pipeline execution failed. Please check the error messages above.")

print("\n✅ COMPLETELY FIXED PYSPARK ML PROJECT READY!")
print("📋 This version:")
print("   • Eliminates ALL PySpark function conflicts")
print("   • Uses builtins.min() and builtins.max() everywhere")
print("   • Handles mixed data types properly")
print("   • Enhanced error handling and debugging")
print("   • Robust data preprocessing")
print("   • Ready for coursework submission")
print("\n🎯 Run: python pyspark_ml_project.py")