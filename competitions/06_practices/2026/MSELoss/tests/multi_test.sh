#!/bin/bash
# 采集多种shape的性能数据

./run_test.sh "(1024,128)" && sleep 3
./run_test.sh "(1024,1024)" && sleep 3
./run_test.sh "(8192,4096)" && sleep 3
