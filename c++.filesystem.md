`<filesystem>`（C++17 起为标准，TS 阶段在 `<experimental/filesystem>` + `std::experimental::filesystem`）是标准库的文件系统库，命名空间 `std::filesystem`，常用别名 `namespace fs = std::filesystem;`。下面按用途分类整理。

## 1. 核心类型

| 类型 | 作用 |
|---|---|
| `fs::path` | 路径对象，所有操作的入口 |
| `fs::directory_entry` | 目录项（缓存了 status、文件名等） |
| `fs::directory_iterator` | 单层目录遍历 |
| `fs::recursive_directory_iterator` | 递归目录遍历 |
| `fs::file_status` / `fs::file_type` | 文件状态/类型（regular、directory、symlink…） |
| `fs::perms` | 权限位 |
| `fs::space_info` | 磁盘容量信息 |
| `fs::path::preferred_separator` | 平台首选分隔符（Windows `\`，POSIX `/`） |

## 2. path 的构造与拼接

```cpp
fs::path p = "data/model.fbx";
fs::path p2{ "dir" };
p2 /= "sub";          // 追加（自动加分隔符）→ dir/sub
p2.append("a.txt");   // 同上
p2 += ".bak";         // 直接字符串拼接 → dir/sub/a.txt.bak
p2.concat("x");       // 同 +=
```

## 3. path 的分解与查询

```cpp
p.filename();     // "model.fbx"
p.stem();         // "model"
p.extension();    // ".fbx"
p.parent_path();  // "data"
p.root_name();    // Windows 盘符 "C:"
p.root_directory(); // "/"
p.relative_path();  // 去掉 root 的部分
p.is_absolute(); p.is_relative();
p.has_extension(); p.has_filename(); p.has_parent_path();
p.begin()/p.end();  // 逐段遍历
```

## 4. path 的修改

```cpp
p.replace_extension(".obj");
p.replace_filename("new.fbx");
p.remove_filename();       // 变成父目录
p.make_preferred();        // 分隔符改成平台惯用
```

## 5. 规范化与相对路径（你问的那行属于这里）

```cpp
fs::absolute(p);            // 基于 cwd 变绝对路径（不解析 .. / 符号链接）
fs::canonical(p);           // 完全规范化，要求路径已存在，否则抛异常
fs::weakly_canonical(p);    // 规范化，允许部分不存在（输出路径首选）
fs::relative(p, base);      // 相对 base 的路径
fs::proximate(p, base);     // 找不到相对关系时退化为绝对
p.lexically_normal();       // 纯字符串层面消解 . 和 ..
p.lexically_relative(base);
p.lexically_proximate(base);
```

关键区别：`canonical` 要真实存在；`weakly_canonical` 容忍不存在；`lexically_*` 只做字符串处理，不访问磁盘。

## 6. 字符串转换（跨平台读写）

```cpp
p.string();        // 本地窄字符串（Windows 可能是 ANSI，慎用）
p.wstring();
p.u8string();      // C++20 返回 std::u8string
p.generic_string();// 始终用 '/'（写配置、比较时更稳定）
p.generic_u8string();
// 反向：fs::u8path(u8"...")
```

## 7. 文件/目录状态查询

```cpp
fs::exists(p);
fs::is_regular_file(p);
fs::is_directory(p);
fs::is_symlink(p);
fs::is_empty(p);
fs::file_size(p);
fs::status(p);          // 跟随符号链接
fs::symlink_status(p);  // 不跟随
fs::equivalent(a, b);   // 是否指向同一文件
fs::space(p);           // capacity/free/available
fs::last_write_time(p); // file_time_type，C++20 可与 system_clock 互转
```

## 8. 目录 / 文件操作

```cpp
fs::create_directory(p);      // 单层，已存在返回 false
fs::create_directories(p);    // 递归创建，类似 mkdir -p
fs::remove(p);                // 删除空目录或单文件
fs::remove_all(p);            // 递归删除
fs::rename(oldp, newp);       // 移动/重命名
fs::copy(from, to, opts);     // 复制（目录需 recursive）
fs::copy_file(from, to, fs::copy_options::overwrite_existing);
fs::resize_file(p, newSize);
fs::permissions(p, fs::perms::owner_all, fs::perm_options::replace);
```

常用 `copy_options`：`recursive`、`overwrite_existing`、`skip_existing`、`update_existing`。

## 9. 目录遍历

```cpp
for (const auto& e : fs::directory_iterator(dir)) {
    if (e.is_regular_file())
        use(e.path(), e.file_size());
}

for (const auto& e :
     fs::recursive_directory_iterator(
         dir, fs::directory_options::skip_permission_denied)) {
    // 递归遍历
}
```

`directory_options` 常用：`skip_permission_denied`、`follow_directory_symlink`。

## 10. 错误处理：两套重载

几乎每个可能失败的操作都有两种形式：

```cpp
// 抛异常版本
fs::create_directories(p);               // 失败抛 fs::filesystem_error

// 不抛异常版本（推荐在可预期失败处使用）
std::error_code ec;
fs::create_directories(p, ec);
if (ec) { /* 处理 */ }
```

`fs::filesystem_error` 携带 `path1()`、`path2()`、`code()`。

## 11. 常见实践要点

- **文件读写不走 filesystem**：内容读写仍用 `std::ifstream/ofstream`、`fopen` 等，`<filesystem>` 只管路径与元数据。
- **输出路径推荐**：`fs::weakly_canonical(fs::absolute(x))`（即你看到的那行），因为目标可能尚未创建。
- **比较路径**：用 `generic_string()` 或先统一规范化，避免 `\` 与 `/`、相对/绝对不一致。
- **遍历中删除元素**：`recursive_directory_iterator` 需用 `disable_recursion_pending()` / 迭代器接口小心处理。
- **深递归可能栈溢出**：`recursive_directory_iterator` 是迭代器，不会像递归函数那样爆栈。
- **时间转换（C++20）**：`file_clock` 与 `system_clock` 之间用 `std::chrono::clock_cast` 或 `file_time_type::clock::to_sys()` 处理。

需要我针对工程里的具体用法（比如 `Converter.cpp` 或某个 `fs::` 调用点）逐处梳理一份现状清单吗？
