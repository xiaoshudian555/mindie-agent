---
name: motor-env-prep
description: "通用 Ascend/Motor 推理环境准备流程：拿到机器信息后先只读探测现状，判断从系统架构识别、驱动固件、容器运行时、Kubernetes、CNI、MindCluster 到工作负载镜像已经准备到哪一步，再按通用顺序从下一步继续准备直至验收。Use for 环境准备、装机器、看准备到哪一步、从下一步继续安装 Ascend/A2 推理环境、装驱动/containerd/K8s/MindCluster/device-plugin/volcano/Motor 镜像。"
---

# Motor / Ascend 通用环境准备

拿到目标机器信息后，**先去机器上只读探测现状，判断已经准备到哪一步，再按下面的通用顺序从下一步继续**。每一步根据实测到的 OS、CPU 架构、NPU 型号、集群角色和网络环境动态适配，不套用写死的固定版本或单机命令。

远程探测与执行遵循 [target and transport](../motor-deploy/references/target-and-transport.md)（优先使用 `mindie-agent` 的远程命令/文件/后台任务工具，长耗时拉镜或构建走异步任务，需要交互确认的 `.run` 安装器启用 TTY）。遇到具体 OS、版本或报错差异时，优先调用 `kb_query` 检索 Ascend 知识库。

## 执行原则

1. **先探测、再汇报、后动手**：先用只读命令摸清机器当前处于哪个阶段（已完成 / 部分完成 / 未开始 / 存在版本冲突），向用户给出简明进度表与续作计划，确认后再修改环境。
2. **断点续作**：已完成且正常的阶段直接跳过；部分完成的阶段只补缺项；遇到与目标不兼容的已有组件或已有健康集群时先停下确认，不擅自覆盖或 `kubeadm reset`。
3. **默认终点与边界**：默认准备到 **S7（MindCluster 就绪 + 目标工作负载/Motor 镜像进入 containerd `k8s.io`）**，也支持按用户要求停在任意阶段。不下载模型权重，不起推理服务，不擅自关闭 `firewalld` 或修改 `SELinux`。
4. **实测为准**：节点 IP、hostname、NPU 型号、卡数和 `accelerator-type` 标签均以目标机实测结果为准，不硬编码。

---

## 通用准备顺序（S1 → S7）

### S1. 探测机器基础信息与当前进度
先在目标机做一次只读巡检，摸清：
- **基础环境**：OS 发行版与版本、CPU 架构（`aarch64` / `x86_64`）、内核版本、cgroup 版本（v1/v2）、主机名与业务 IP、网络及镜像源可达性。
- **硬件与角色**：PCI NPU 设备型号与卡数；明确本次是单机新建集群还是加入已有集群（worker / control-plane）。
- **现状盘点**：顺带检查 S2~S7 各项是否已存在或可用（`npu-smi`、containerd/docker、Ascend runtime、kubelet/kubeadm/kubectl、集群节点与 CNI、MindCluster 组件与 NPU 资源上报、containerd 镜像），确定断点位置。

### S2. 安装 NPU 驱动与固件
- 根据 S1 探测到的 **OS、CPU 架构和 NPU 型号**选择对应的软件源或官方 HDK 安装包，补齐内核头文件与编译依赖，创建所需用户（如 `HwHiAiUser`）。
- 按**先驱动、后固件**的顺序安装。
- 安装完成后需要**重启机器**（重启前告知用户）；重启恢复后重新验证 `npu-smi info` 能看到全部 NPU 卡，再进入下一步。

### S3. 准备容器运行时
- 安装与目标 Kubernetes 兼容的 `containerd` 与 `runc`（按需安装 Docker 用于本地构建或拉取/导出镜像）。
- 配置 `containerd` 使用 `SystemdCgroup = true`，并确保 sandbox `pause` 镜像指向可达仓库。
- 安装与本机架构匹配的 **Ascend Docker Runtime**（覆盖 `containerd` 及需要时的 `docker` 场景；注意 `.run` 安装器接受 EULA 通常需要 TTY）。
- 确认开启内核转发 `net.ipv4.ip_forward = 1`。

### S4. 准备 Kubernetes 节点
- 安装与 MindCluster 兼容版本的 `kubelet`、`kubeadm`、`kubectl`（避开系统源里过旧的不兼容版本）。
- 根据网络环境配置可用的控制面镜像源，按 cgroup 版本（v1/v2）适配 kubelet 配置。
- **单机**：执行 `kubeadm init`、配置 kubeconfig，并去除 control-plane 污点以允许调度工作负载。
- **多节点**：使用集群提供的 join 信息执行 `kubeadm join`，不在新节点重复初始化。

### S5. 准备容器网络（CNI）
- 确认 `/opt/cni/bin` 存在标准 CNI 插件（尤其是 `loopback`，缺少会导致 Pod 沙箱创建失败）。
- **单机**：部署与 `podSubnet` 匹配的 CNI 插件（如 Flannel；若外部镜像源限速可提前导出再导入 `ctr -n k8s.io`）。
- **多节点**：确保新节点能拉取或已导入集群现有 CNI 镜像，不重复 apply 集群级网络 YAML。
- 验收标准：CoreDNS 与网络组件均 `Running`，目标节点状态为 `Ready`。

### S6. 部署 MindCluster 组件
- 准备宿主机前置（如 `/etc/vnpu.cfg`、`/var/log/mindx-dl` 日志目录等）。
- 按节点角色和实际硬件给节点打标签（计算节点打 `workerselector`，控制面打 `masterselector`，单机两者都打；并按实际卡型和卡数打 `accelerator` 与 `accelerator-type`）。
- 准备与本机架构和 K8s 版本匹配的 MindCluster 组件镜像（Volcano、device-plugin、NodeD、Infer Operator、ClusterD）并确保进入 containerd `k8s.io`（本机 Docker 较旧时避开不兼容的基础镜像 Dockerfile）。
- **单机**：按顺序部署 Volcano → device-plugin → NodeD → Infer Operator → ClusterD。
- **多节点新增 worker**：不重复部署已有全局组件，重点确保本机前置、镜像与标签到位，等待 DaemonSet 调度就绪。
- 验收标准：相关组件均 `Running`，且节点可分配 NPU 资源数等于 `npu-smi` 实测卡数。

### S7. 准备目标工作负载镜像（可选，默认 Motor 镜像）
- 拉取或导入目标架构/机型对应的推理镜像（如 Motor 镜像）到 containerd `k8s.io` 命名空间。
- 验收标准：`ctr -n k8s.io images ls` 可看到目标镜像。

---

## 最终验收与后续衔接

到达目标阶段后做一次汇总核验（默认到 S7）：
- `npu-smi info` 识别全部 NPU 卡
- `kubectl get nodes` 目标节点为 `Ready`
- 节点上报的可分配 NPU 数量等于实际卡数
- MindCluster 组件全部 `Running`
- 目标工作负载镜像已进入 containerd `k8s.io`

环境就绪后，如需拉起推理服务，转入 [motor-deploy](../motor-deploy/SKILL.md)。
