#!/bin/bash
#
# @file analyzer.sh
# @brief Compiles the test app with gcc's static analyzer.
#
# This script compiles the test application, which contains the library's
# sources, with gcc's static analyzer (-fanalyzer), for the portable target.
# -Werror is in the flag set, so every analyzer report turns into a build
# failure, which fails the CI job. The analyzer reports at compile time, so
# the job runs no binary.
#
# @usage
# Run this script from the root of your project:
#   .github/analyzer.sh;

# Determine the directory of the script.
script_path=$(readlink -f "$0");
if [ $? -ne 0 ]; then
  echo "Readlink Failed!";
  exit 1;
fi
SCRIPT_DIR=$(dirname "$script_path");
if [ $? -ne 0 ]; then
  echo "Dirname Failed!";
  exit 1;
fi
# Load helper functions.
source "$SCRIPT_DIR/helper.sh";
if [ $? -ne 0 ]; then
  echo "Loading the helper functions Failed!";
  exit 1;
fi

# Global settings.
BASE_NAME='libdense';   # Base name for the project.
PROJECT_PATH=$(pwd);   # Root path of the project.
TARGET='x86-64-v2';    # Portable target for the analyzed build.

# Search paths for library and test code.
CODE_SEARCH_PATHS="$PROJECT_PATH/include $PROJECT_PATH/src $PROJECT_PATH/tests";

# Build path.
BASE_BUILD_PATH="$PROJECT_PATH/build/analyzer";

# Clean up the build directory before the build.
clean_directory "$BASE_BUILD_PATH";

# Get the list of code files to compile.
files_to_compile=$(get_files_to_compile "$CODE_SEARCH_PATHS");
if [ $? -ne 0 ]; then
  echo "Get the files to compile Failed!";
  exit 1;
fi

# Compile the test app with the static analyzer, linking the math library for
# the square root; -Werror fails the build on any analyzer report.
gcc -O3 -march="$TARGET" -ffp-contract=off -g -fpic -Wall -Werror -pedantic-errors -std=c11 $FAMILY_WARNING_FLAGS -fanalyzer -o "$BASE_BUILD_PATH/$BASE_NAME.app" $files_to_compile -lm;
if [ $? -ne 0 ]; then
  echo "Compile Failed! The static analyzer may have reported a problem.";
  exit 1;
fi

# Clean precompiled header files from the project directories.
clean_project_precompiled_headers "$PROJECT_PATH" > /dev/null;
