#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ANDROID_DIR="$ROOT/android"
BACKEND="${1:-mnn}"
DURATION="${DURATION:-20}"
APK="$ANDROID_DIR/app/build/outputs/apk/debug/app-debug.apk"

cd "$ANDROID_DIR"
./build_android.sh "$BACKEND"

adb push "$APK" /data/local/tmp/hand_gesture.apk > /dev/null
adb shell pm install -r -t /data/local/tmp/hand_gesture.apk > /dev/null

adb logcat -c
adb shell am force-stop com.example.handgesture
adb shell am start -n com.example.handgesture/.MainActivity > /dev/null
sleep 5
adb shell input tap 180 447
sleep "$DURATION"
adb logcat -d -s HandGesture > "$ROOT/tools/android_${BACKEND}_timing.log"
echo "saved $ROOT/tools/android_${BACKEND}_timing.log"
