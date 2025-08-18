#!/usr/bin/python3
from app import app

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
    # app.run(debug=True, host="192.168.1.108")
    # 本地访问：浏览器打开 → http://127.0.0.1:5000
    # 局域网访问：同一网络下的设备访问 → http://<你的IP>:5000（如 http://192.168.1.16:5000）

