# 手机壳模板制作器专业版

Windows 桌面软件，用本地视频建立可重复使用的手机壳印刷面模板，再把设计图按模板的透视和运动合成到成片中。无需云端模型服务。

## 功能

- 批量导入视频，按内容去重，保存本地 SQLite 工作队列
- 在清晰画面上标记印刷区域四角，运行双向光流跟踪
- 复核低置信度、遮挡和侧转片段，支持关键帧补标和局部重算
- 标记完全不可见的区间，缺少可见轨迹的帧会阻止模板入库
- 保存为可移动的 .casepack 单文件模板
- 在模板库中搜索和分类，组合多个模板与图片批量导出 MP4
- 支持画面合成、音轨处理、After Effects 交换包和中断恢复

自动跟踪用于建立初稿。反光、强遮挡、快速侧转或纹理不足的片段需要人工复核。软件面向近似平面的手机壳背面，不负责更换边框、整只手机或人物。

## 环境要求

- Windows 10 或 11，64 位
- Python 3.12
- FFmpeg Windows 可执行文件 ffmpeg.exe，和许可证说明一起放在项目根目录

仓库包括当前开发使用的 FFmpeg 可执行文件和随附许可证说明。其他运行依赖由 requirements.txt 锁定。

## 从源码运行

在项目根目录运行 PowerShell：

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe desktop.py

## 构建 Windows 发行目录

在 PowerShell 中调用构建脚本，并提供 Python 解释器和新的构建目录：

    ./build_pro.ps1 -Python (Resolve-Path .\.venv\Scripts\python.exe).Path -Build C:\Build\CaseTemplateStudio

发行目录会写入 -Build 指定位置下的 dist\手机壳模板制作器专业版。如果项目根目录含有内置 .casepack 示例，构建脚本也会复制它们。公开仓库不附带原视频生成的示例模板，避免发布个人素材。

## 本地数据

首次运行会在程序目录建立模板库、缓存及工作库。正式安装时请把这些目录放在有写入权限的位置。工作库包含队列状态、封面和复核记录。单个 .casepack 包含该模板所引用的视频及模板图层，分享前先检查其内容和许可。

用户视频、成片、模板包、数据库、缓存及本机打包产物均由 .gitignore 排除。GitHub 仓库面向源码和构建材料。

## 主要入口

- desktop.py：桌面应用启动入口
- studio.py、canvas.py：主编辑器和画布
- batch_view.py、production_queue.py：批量制版和任务队列
- catalog.py、matrix_export.py：模板索引和矩阵批量导出
- production_track.py、production_surface.py、production_light.py：跟踪、表面合成和光照处理
- build_pro.ps1：Windows 打包脚本
- 使用说明.txt：中文操作指南
- ae_bridge/：After Effects 交换脚本和说明

## 许可说明

仓库当前未声明整套应用的开源许可证。第三方组件和 FFmpeg 的许可证以各自的发行说明为准。发布或再分发前，请核对每个依赖、编解码器构建选项和素材的许可证。
