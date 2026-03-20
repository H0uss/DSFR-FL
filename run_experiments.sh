#!/bin/bash

CONFIG_DIR="conf"

# Check if directory exists
if [ ! -d "$CONFIG_DIR" ]; then
  echo "Directory $CONFIG_DIR does not exist. Exiting."
  exit 1
fi

# Loop through all YAML files in the directory
for config_path in "$CONFIG_DIR"/*.yaml; do
  config_file=$(basename "$config_path")         # Extract filename only
  config_name="${config_file%.yaml}"             # Remove .yaml extension

  echo "Running experiment with config: $config_name"
  python main.py --config-name="$config_name"
done
