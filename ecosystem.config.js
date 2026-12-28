module.exports = {
  apps: [
    {
      name: "smashmentor-api",
      cwd: "D:\\CODE\\badmintonlab\\SmashMentor",
      script: "host_server.py",
      interpreter: "D:\\CODE\\badmintonlab\\SmashMentor\\venv\\Scripts\\python.exe",
      windowsHide: true,
      autorestart: true,
      max_restarts: 10,
      restart_delay: 4000,
    },
    {
      name: "smashmentor-tunnel",
      cwd: "D:\\CODE\\badmintonlab\\SmashMentor",
      script: "C:\\Program Files (x86)\\cloudflared\\cloudflared.exe",
      args: "tunnel --url http://127.0.0.1:8000",
      interpreter: "none",
      windowsHide: true,
      autorestart: true,
      restart_delay: 3000,
    },
  ],
};
