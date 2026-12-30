#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="${1:-release}"
APP_DIR="$ROOT/build/MonLearner.app"

echo "[bundle] Building MonLearnerApp ($CONFIG)..."
SDK_VER="$(xcrun --show-sdk-version --sdk macosx)"
swift build --package-path "$ROOT" -c "$CONFIG" --product MonLearnerApp \
  -Xlinker -platform_version -Xlinker macos -Xlinker 15.0 -Xlinker "$SDK_VER"

BIN_PATH="$(swift build --package-path "$ROOT" -c "$CONFIG" --show-bin-path)/MonLearnerApp"

rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"
cp "$BIN_PATH" "$APP_DIR/Contents/MacOS/MonLearnerApp"
chmod +x "$APP_DIR/Contents/MacOS/MonLearnerApp"

cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>ru</string>
  <key>CFBundleExecutable</key>
  <string>MonLearnerApp</string>
  <key>CFBundleIdentifier</key>
  <string>dev.ivabus.monlearner</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>MonLearner</string>
  <key>CFBundleDisplayName</key>
  <string>MonLearner</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>15.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSPrincipalClass</key>
  <string>NSApplication</string>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key>
    <true/>
  </dict>
</dict>
</plist>
PLIST

ICON_INFO="$(mktemp -d)"
trap 'rm -f "$ICON_INFO/partial.plist"; rmdir "$ICON_INFO"' EXIT
xcrun actool "$ROOT/../ios/MonLearnerIOS/MonLearner.icon" \
  --platform macosx --minimum-deployment-target "$SDK_VER" --target-device mac \
  --app-icon MonLearner --compile "$APP_DIR/Contents/Resources" \
  --output-partial-info-plist "$ICON_INFO/partial.plist" --warnings --notices --errors
/usr/libexec/PlistBuddy -c "Merge '$ICON_INFO/partial.plist'" "$APP_DIR/Contents/Info.plist"

echo "[bundle] Ready: $APP_DIR"
