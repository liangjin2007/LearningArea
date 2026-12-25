## 在Windows上使用VSCode开发
- 方式1
```
New Terminal -> wsl
cd ~

code . # 会安装vscode wsl server

在Extensions中搜索Python
点击Python Debugger, 在右侧中点击 Install in wsl
```

-方式2, 这个方式更好一些
```
在Windows侧VSCode的Extensions中搜WSL，安装WSL扩展。

Ctrl+Shift+P, -> Connect to WSL  -> Open Folder -> Select the WSL2 directory ->VSCode中看到的代码就是wsl2中的 -> 打开Terminal是wsl2路径。

```


- 远程下载安装包时老是提示无响应需Reopen的问题, 不要直接在 VS Code 集成终端里跑，用 tmux 包一层（最有效）
```
这样即使 VS Code 终端断开，安装进程仍然在 tmux 里继续跑，重连后 tmux attach 看进度就行：
sudo apt update && sudo apt install -y tmux
tmux new -s setup
在 tmux 里执行（顺便减少输出和网络超时）：
export UV_NO_PROGRESS=1
export UV_HTTP_TIMEOUT=600
export UV_CONCURRENT_DOWNLOADS=4
export UV_LINK_MODE=copy

cd ~/Desktop/IsaacLab-Realman-DM
bash SetupLerobotAndIsaacLab.sh 2>&1 | tee ~/setup.log
断开后重新连接：
tmux attach -t setup      # 还在跑就直接看
tail -f ~/setup.log       # 或另开终端看日志
```

