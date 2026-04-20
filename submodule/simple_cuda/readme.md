# example for install cuda extension

该文件夹展示了如何将自己编写的 CUDA 代码编译并绑定 python 接口，安装到 python 环境中，允许作为 python 包在任意路径导入。

+ 该代码内含有 torch 头文件定义的数据结构，编译和运行时都需要链接到 torch 库。若独立编译 vector_add 库，可能需要手动在 setup.py 中添加链接

```
runtime_library_dirs=['/home/stutorche/pytorch/torch/lib']
```

在使用 `python setup.py build_ext --inplace` 构建后，可查看编译后 elf 文件内的链接是否正常

```
# 检查生成的 .so 文件的 RPATH
readelf -d vector_add.cpython-310-x86_64-linux-gnu.so | grep RPATH

# 检查依赖链接
ldd vector_add.cpython-310-x86_64-linux-gnu.so
```

+ 若需要在其他地方使用该库，可以尝试

```
python setup.py build
python setup.py install
```

将使得编译后文件复制到标准库路径下

```
(bert) stutorche@inspur-NF5280M5:~/bert/submodule$ python -c "import sys; print('\n'.join(sys.path))"

/home/stutorche/miniconda3/envs/bert/lib/python310.zip
/home/stutorche/miniconda3/envs/bert/lib/python3.10
/home/stutorche/miniconda3/envs/bert/lib/python3.10/lib-dynload
/home/stutorche/miniconda3/envs/bert/lib/python3.10/site-packages
(bert) stutorche@inspur-NF5280M5:~/bert/submodule$ python -c "import vector_add; print(vector_add.__file__)"
/home/stutorche/miniconda3/envs/bert/lib/python3.10/site-packages/vector_add.cpython-310-x86_64-linux-gnu.so
```

+ 可编辑安装会遇到构建时的依赖问题，让我们暂时忽略这个方法