# Source this file from zsh or bash. No Python packages are installed on macOS.
rl-py() {
  local rl_host_dir="$(pwd -P)"
  local rl_shared_root="$HOME/shared_volumes"
  local rl_mount_dir
  local rl_vm_dir
  local rl_work_dir
  case "$rl_host_dir" in
    "$rl_shared_root"|"$rl_shared_root"/*)
      # Mount the repository so sibling videos/ is visible from every demo.
      # Outside a repository, retain the ordinary current-directory mount.
      rl_mount_dir="$(git -C "$rl_host_dir" rev-parse --show-toplevel 2>/dev/null)" || rl_mount_dir="$rl_host_dir"
      case "$rl_mount_dir" in
        "$rl_shared_root"|"$rl_shared_root"/*) ;;
        *) rl_mount_dir="$rl_host_dir" ;;
      esac
      rl_vm_dir="/shared_volumes${rl_mount_dir#"$rl_shared_root"}"
      rl_work_dir="/work${rl_host_dir#"$rl_mount_dir"}"
      ;;
    *)
      printf '%s\n' 'rl-py: run from ~/shared_volumes or one of its subdirectories.' >&2
      return 1
      ;;
  esac
  podman run --rm --pull=never -i -v "$rl_vm_dir":/work -w "$rl_work_dir" rl-mujoco:1.0.0 python "$@"
}
