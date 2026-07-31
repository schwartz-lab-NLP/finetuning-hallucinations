#!/usr/bin/env python3
"""
Convert JSON classified datasets to efficient Parquet format
This will dramatically reduce memory usage and loading time
"""

import json
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import argparse
import os
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def convert_json_to_parquet(json_path: str, output_dir: str = None) -> str:
    """Convert JSON dataset to Parquet format"""

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    # Generate output path
    if output_dir is None:
        output_dir = os.path.dirname(json_path)

    json_name = Path(json_path).stem
    parquet_path = os.path.join(output_dir, f"{json_name}.parquet")

    logger.info(f"Converting {json_path} to {parquet_path}")

    # Load JSON data
    logger.info("Loading JSON data...")
    with open(json_path, 'r') as f:
        data = json.load(f)

    logger.info(f"Loaded {len(data)} examples")

    # Convert to DataFrame
    logger.info("Converting to DataFrame...")
    df = pd.DataFrame(data)

    # Optimize data types
    logger.info("Optimizing data types...")

    # Convert category to categorical (much more memory efficient)
    if 'category' in df.columns:
        df['category'] = df['category'].astype('category')

    # Convert relation to categorical if present
    if 'relation' in df.columns:
        df['relation'] = df['relation'].astype('category')

    # Ensure string columns are efficient
    string_columns = ['question', 'answer', 'entity']
    for col in string_columns:
        if col in df.columns:
            df[col] = df[col].astype('string')

    # Save to Parquet with compression
    logger.info("Saving to Parquet...")
    df.to_parquet(
        parquet_path,
        compression='snappy',  # Good balance of speed and compression
        index=False,
        engine='pyarrow'
    )

    # Compare file sizes
    json_size = os.path.getsize(json_path) / 1024 / 1024  # MB
    parquet_size = os.path.getsize(parquet_path) / 1024 / 1024  # MB
    compression_ratio = json_size / parquet_size if parquet_size > 0 else 0

    logger.info(f"Conversion complete!")
    logger.info(f"  JSON size: {json_size:.1f} MB")
    logger.info(f"  Parquet size: {parquet_size:.1f} MB")
    logger.info(f"  Compression ratio: {compression_ratio:.1f}x smaller")

    # Show data info
    logger.info(f"Dataset info:")
    logger.info(f"  Total examples: {len(df)}")
    if 'category' in df.columns:
        category_counts = df['category'].value_counts()
        for category, count in category_counts.items():
            logger.info(f"  {category}: {count} examples")

    return parquet_path


def convert_chunked_parquet(json_path: str, output_dir: str = None, chunk_size: int = 10000) -> str:
    """Convert JSON to Parquet in chunks for very large files"""

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    # Generate output path
    if output_dir is None:
        output_dir = os.path.dirname(json_path)

    json_name = Path(json_path).stem
    parquet_path = os.path.join(output_dir, f"{json_name}_chunked.parquet")

    logger.info(f"Converting {json_path} to chunked Parquet: {parquet_path}")
    logger.info(f"Using chunk size: {chunk_size}")

    # Load JSON data
    logger.info("Loading JSON data...")
    with open(json_path, 'r') as f:
        data = json.load(f)

    logger.info(f"Loaded {len(data)} examples")

    # Process in chunks
    total_chunks = (len(data) + chunk_size - 1) // chunk_size
    logger.info(f"Processing {total_chunks} chunks...")

    # Create Parquet writer
    schema = None
    writer = None

    try:
        for i in range(0, len(data), chunk_size):
            chunk_data = data[i:i + chunk_size]
            logger.info(f"Processing chunk {i // chunk_size + 1}/{total_chunks} ({len(chunk_data)} examples)")

            # Convert chunk to DataFrame
            df_chunk = pd.DataFrame(chunk_data)

            # Optimize data types
            if 'category' in df_chunk.columns:
                df_chunk['category'] = df_chunk['category'].astype('category')
            if 'relation' in df_chunk.columns:
                df_chunk['relation'] = df_chunk['relation'].astype('category')

            string_columns = ['question', 'answer', 'entity']
            for col in string_columns:
                if col in df_chunk.columns:
                    df_chunk[col] = df_chunk[col].astype('string')

            # Convert to Arrow table
            table = pa.Table.from_pandas(df_chunk)

            # Create writer on first chunk
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(parquet_path, schema, compression='snappy')

            # Write chunk
            writer.write_table(table)

            # Clean up
            del df_chunk, table

    finally:
        if writer:
            writer.close()

    # Compare file sizes
    json_size = os.path.getsize(json_path) / 1024 / 1024  # MB
    parquet_size = os.path.getsize(parquet_path) / 1024 / 1024  # MB
    compression_ratio = json_size / parquet_size if parquet_size > 0 else 0

    logger.info(f"Chunked conversion complete!")
    logger.info(f"  JSON size: {json_size:.1f} MB")
    logger.info(f"  Parquet size: {parquet_size:.1f} MB")
    logger.info(f"  Compression ratio: {compression_ratio:.1f}x smaller")

    return parquet_path


def main():
    parser = argparse.ArgumentParser(description="Convert JSON datasets to Parquet format")
    parser.add_argument("json_file", help="Path to JSON file to convert")
    parser.add_argument("--output_dir", help="Output directory (default: same as input)")
    parser.add_argument("--chunked", action="store_true", help="Use chunked processing for large files")
    parser.add_argument("--chunk_size", type=int, default=10000, help="Chunk size for chunked processing")

    args = parser.parse_args()

    try:
        if args.chunked:
            parquet_path = convert_chunked_parquet(args.json_file, args.output_dir, args.chunk_size)
        else:
            parquet_path = convert_json_to_parquet(args.json_file, args.output_dir)

        logger.info(f"✅ Conversion successful: {parquet_path}")

    except Exception as e:
        logger.error(f"❌ Conversion failed: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
