To run this C++ library, you must first build it as python-importable executable by running the build.sh script:
- cd into stats_library
- run ./build.sh
- If you get a "Permission denied" error, run chmod +x build.sh and try again. (chmod u+r+x build.sh)
- If you get other errors, it might be useful to delete the build folder and try again. (rm -rf build)

This will create a build/stats_library.so file that can be imported in python scripts.