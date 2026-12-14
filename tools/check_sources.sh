#!/usr/bin/env bash
# 资源体检：三条链路各自是否可用（只看前 1KB，不拉全量）
PAGE_CDN=https://aka.doubaocdn.com/s/EZKVVU7D2w
check(){ printf '%-46s ' "$2"; code=$(curl -sL -m 20 -r 0-1023 -o /dev/null -w '%{http_code}' "$1"); echo "$code"; }
echo "== 模型源 =="
check https://aka.doubaocdn.com/s/KbXDLY8UVg "cathedral @ 豆包CDN"
check https://aka.doubaocdn.com/s/7BwELKwP7L "ada       @ 豆包CDN"
check https://aka.doubaocdn.com/s/e1sNGQACwN "leon      @ 豆包CDN"
check https://liu233jh.github.io/gothic-cathedral-showcase/assets/cathedral_web.glb "cathedral @ Pages"
check https://liu233jh.github.io/gothic-cathedral-showcase/assets/ada_1k.glb "ada       @ Pages"
check https://liu233jh.github.io/gothic-cathedral-showcase/assets/leon_1k.glb "leon      @ Pages"
echo "== 页面 =="
check "$PAGE_CDN" "页面 @ 豆包CDN"
check https://liu233jh.github.io/gothic-cathedral-showcase/ "页面 @ Pages"
