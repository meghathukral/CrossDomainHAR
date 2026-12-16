"""Resolve dataset paths from environment variables / repo defaults."""
import os
import paths

def get_dataset_locs(args):
    folder_name = paths.data_root()
    args.source_root_dir = os.path.join(
        folder_name, args.source_dataset, 'all_data', 'as_source')
    return args
