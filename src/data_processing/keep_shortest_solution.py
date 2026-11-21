import os
import pandas as pd
from datasets import load_from_disk

def keep_shortest_solution(input_path, output_path):
    print(f"Loading dataset from {input_path}...")

    ds = load_from_disk(input_path)
    print(f"Original dataset size: {len(ds)}")

    print("Converting to pandas DataFrame...")
    df = ds.to_pandas()

    print("Calculating solution lengths...")
    df['solution_length'] = df['source'].str.len()

    print("Filtering for the shortest solution per problem...")
    df_sorted = df.sort_values(by=['problem_id', 'solution_length'])
    
    df_shortest = df_sorted.drop_duplicates(subset='problem_id', keep='first')

    print(f"Filtered dataset size: {len(df_shortest)}")

    from datasets import Dataset
    final_df = df_shortest.drop(columns=['solution_length'])
    shortest_ds = Dataset.from_pandas(final_df, preserve_index=False)

    print(f"Saving filtered dataset to {output_path}...")
    shortest_ds.save_to_disk(output_path)
    print("Done!")

if __name__ == "__main__":
    INPUT_PATH = "data/codeforces/raw/no_triple_quotes_train"
    OUTPUT_PATH = "data/codeforces/raw/no_triple_quotes_train_shortest"
    
    keep_shortest_solution(INPUT_PATH, OUTPUT_PATH)
