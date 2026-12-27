import os
import pandas as pd

csv_input_directory = "./csv/"

def merge_all_csv_files(input_directory, output_file):
    """
    Merges all CSV files in the specified input directory into a single CSV file.

    Parameters:
    input_directory (str): The path to the directory containing the CSV files to merge.
    output_file (str): The path to the output CSV file where the merged data will be saved.

    Returns:
    None
    """

    # List to hold dataframes
    dataframes = []

    # Iterate through all files in the input directory
    for filename in os.listdir(input_directory):
        if filename.endswith('.csv'):
            file_path = os.path.join(input_directory, filename)
            # Read the CSV file into a dataframe
            df = pd.read_csv(file_path)
            dataframes.append(df)

    # Concatenate all dataframes into a single dataframe
    merged_df = pd.concat(dataframes, ignore_index=True)

    # Save the merged dataframe to the output CSV file
    merged_df.to_csv(output_file, index=False)

merge_all_csv_files(csv_input_directory, 'merged_output.csv')