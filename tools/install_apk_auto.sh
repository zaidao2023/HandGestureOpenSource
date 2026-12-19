#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# 自动完成 APK 安装，并替你点掉华为/EMUI 弹出的多级确认框。
#
# 背景：在这台设备上 `adb install` 会被系统接管，依次弹出
#   1) com.android.packageinstaller/.InstallStaging  「风险提示」→ 继续安装
#   2) 应用市场 InstallDistActivity（安装来源：PC 工具）→ 勾选+继续安装
#   3) 偶尔 com.huawei.coauthservice 统一认证 —— **只能机主本人**人脸/指纹/密码
# 前两关本脚本自动点；第 3 关会打印提示并停下等待，完成后再次运行即可。
#
# 用法（Windows Git Bash 或 WSL2 均可）：
#   ./tools/install_apk_auto.sh                          # 默认路径的 debug APK
#   ./tools/install_apk_auto.sh <apk 路径>
#   ADB=/path/to/adb ./tools/install_apk_auto.sh         # 指定 adb
#
# 为什么用 uiautomator dump 动态取按钮中心：按钮文字/位置随系统语言与版本变化，
# 写死坐标会在别的机器上点空（本项目早期就踩过这个坑）。
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APK="${1:-$SCRIPT_DIR/../android/app/build/outputs/apk/debug/app-debug.apk}"

if [ -z "${ADB:-}" ]; then
  for c in adb "/c/Users/jiafc/AppData/Local/Android/Sdk/platform-tools/adb.exe"; do
    if command -v "$c" >/dev/null 2>&1; then ADB="$c"; break; fi
  done
fi
if [ -z "${ADB:-}" ]; then
  echo "找不到 adb。请用 ADB=/path/to/adb $0" >&2
  exit 2
fi
if [ ! -f "$APK" ]; then
  echo "找不到 APK: $APK" >&2
  exit 2
fi

XML=""
dump_ui() {
  "$ADB" shell uiautomator dump /sdcard/qoder_ui.xml >/dev/null 2>&1
  XML="$("$ADB" shell cat /sdcard/qoder_ui.xml 2>/dev/null)"
}
bounds_center() {  # $1 = 在 XML 里定位节点的关键字
  local b
  b="$(printf '%s' "$XML" | tr '<' '\n<' | grep -F "$1" \
        | grep -o 'bounds="\[[0-9]*,[0-9]*\]\[[0-9]*,[0-9]*\]"' | head -1 \
        | grep -o '[0-9]\+' | tr '\n' ' ')"
  set -- $b
  [ -n "${4:-}" ] || return 1
  "$ADB" shell input tap $(( ($1 + $3) / 2 )) $(( ($2 + $4) / 2 )) >/dev/null 2>&1
}

echo "安装: $APK"
# adb.exe 是 Windows 程序，不认 /h/... 这种 MSYS 路径，统一转成 H:/...
if command -v cygpath >/dev/null 2>&1; then
  APK_ARG="$(cygpath -m "$APK")"
else
  APK_ARG="$APK"
fi
"$ADB" install -r "$APK_ARG" > /tmp/hg_adb_install.log 2>&1 &
INSTALL_PID=$!
auth_notified=0

for _ in $(seq 1 120); do
  focus="$("$ADB" shell dumpsys window 2>/dev/null | grep -o 'mCurrentFocus=.*')"
  case "$focus" in
    *InstallStaging*)
      dump_ui; bounds_center 'text="继续安装"' ;;
    *InstallDistActivity*)
      # 「继续安装」按钮在勾选「已了解风险」之前是 enabled="false"，点了没反应。
      dump_ui
      if printf '%s' "$XML" | tr '<' '\n<' | grep -F 'hidden_card_install_button_continue' \
           | grep -q 'enabled="false"'; then
        bounds_center 'hidden_card_checkbox"'
        sleep 1
        dump_ui
      fi
      bounds_center 'install_button_continue' ;;
    *UnifiedAuthentication*)
      if [ "$auth_notified" -eq 0 ]; then
        echo ">>> 设备弹出「统一认证」，请在手机上用人脸/指纹/锁屏密码确认。"
        auth_notified=1
      fi
      ;;
  esac
  sleep 2
  kill -0 "$INSTALL_PID" 2>/dev/null || break
done

wait "$INSTALL_PID"
rc=$?
echo "--- adb install 退出码: $rc"
tail -3 /tmp/hg_adb_install.log
exit "$rc"
