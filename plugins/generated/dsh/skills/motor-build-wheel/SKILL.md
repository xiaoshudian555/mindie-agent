---
name: motor-build-wheel
description: "Build a Motor wheel using the selected source and a compatible target runtime. Use for Motor wheel 构建、打包、源码替换前准备; build output does not imply installing it or restarting services."
---

# Motor package build

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Read [target and transport](../motor-deploy/references/target-and-transport.md)
for remote work and [Motor knowledge](../motor-knowledge/SKILL.md) when prior
experience or a verified reusable result is relevant. Use current source and
live evidence to check applicability; knowledge failure does not block other work.

Separate three tasks: source preparation, artifact build, and installing that
artifact into a running service. Execute only the requested scope.

Inspect selected source revision plus dirty content, native build.sh/build
metadata, target image digest/runtime Python/architecture and ABI dependencies
(including Rust/protobuf/native libraries where this version uses them).
Prefer the existing native build path in a compatible runtime container; a
host-native build is acceptable only with demonstrated compatibility. Do not
hardcode Docker or a local workstation limitation as a product requirement.

Use a unique task-owned build/output directory, preserving existing artifacts.
For container builds mount input read-only and build from a disposable copy if
the native builder modifies source. Verify the existing image/runtime; downloading
an image or installing toolchains needs coverage in the requested setup scope.
Never clean a shared dist directory or overwrite fixed remote source implicitly.

Run the native builder as one tracked job, inspect exit status, identify exact
produced distributions and record hashes, source/dirty identity, runtime and
build logs. Verify wheel metadata and relevant native dependencies; a filename
or successful archive creation alone does not establish target compatibility.
Reuse artifacts only when their provenance/content and runtime match the task.

Deliver the artifact and checks. Do not edit boot.sh, apply resources or restart
as a side effect of building. If installation was also requested, return to
[motor-deploy lifecycle](../motor-deploy/references/lifecycle.md): verify the
native boot/install path, every affected node/Pod's artifact visibility, exact
change scope, and post-install loaded package identity. Never use source
PYTHONPATH injection as a substitute for installed runtime packages.
