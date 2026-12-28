const STORAGE_GUEST_KEY = 'smashvision_guest_v1';
const STORAGE_TOKEN_KEY = 'smashvision_token_v2';

// Tự động trỏ sang cổng 8000 nếu người dùng mở nhầm qua Live Server (vd: cổng 5500) hoặc file://
const API_BASE = (() => {
  if (window.location.protocol === 'file:') return 'http://localhost:8000';
  const host = window.location.hostname;
  const port = window.location.port;
  if ((host === 'localhost' || host === '127.0.0.1') && port && port !== '8000') {
    return `http://${host}:8000`;
  }
  return '';
})();

function getStoredToken() {
  try {
    return localStorage.getItem(STORAGE_TOKEN_KEY) || '';
  } catch {
    return '';
  }
}

function setStoredToken(token) {
  try {
    if (token) localStorage.setItem(STORAGE_TOKEN_KEY, token);
    else localStorage.removeItem(STORAGE_TOKEN_KEY);
  } catch {
    /* bỏ qua */
  }
}

function apiUrl(path) {
  if (!path) return path;
  if (path.startsWith('http://') || path.startsWith('https://')) return path;
  return API_BASE + path;
}

const STROKE_LABELS = {
  smash: { name: 'Smash (Đập cầu)', color: '#f87171' },
  drive: { name: 'Drive (Tạt cầu)', color: '#38bdf8' },
  net_shot: { name: 'Net Shot (Bỏ nhỏ)', color: '#4ade80' },
  lift: { name: 'Lift (Phông / Lốp)', color: '#fbbf24' },
  block: { name: 'Block (Chặn cầu)', color: '#a78bfa' }
};

const OLD_STATIC_TIPS = new Set([
  'Mở vai sâu, xoay hông trước khi gập cổ tay và bắt cầu ở điểm cao nhất.',
  'Giữ vợt trước mặt, thu gọn biên độ vung tay để tăng tốc độ phản tạt.',
  'Chùng gối thấp, bước chân thuận dứt khoát và giữ cổ tay mềm khi chạm cầu.',
  'Đẩy lực từ chân sau lên cẳng tay để đưa cầu sâu về cuối sân đối phương.',
  'Hạ trọng tâm rộng bằng vai, mở mặt vợt ổn định để triệt tiêu lực đập.'
]);

const JOINT_LABELS = {
  left_elbow: 'Khuỷu tay trái',
  right_elbow: 'Khuỷu tay phải',
  left_shoulder: 'Vai trái',
  right_shoulder: 'Vai phải',
  left_hip: 'Hông trái',
  right_hip: 'Hông phải',
  left_knee: 'Gối trái',
  right_knee: 'Gối phải',
  trunk_lean: 'Độ nghiêng thân'
};

const PHASE_LABELS = {
  before_hit: 'Trước đánh',
  hit: 'Lúc chạm cầu (keyframe)',
  after_hit: 'Sau đánh'
};

let authenticatedUser = null;
let accountVideos = [];
let accountHits = [];
let guestHeartbeatTimer = null;

/* ===================== KHÁCH (CHƯA ĐĂNG NHẬP) =====================
 * Dữ liệu của khách gắn với guest_id trong sessionStorage và tự động được
 * server xóa sau khi khách rời trang hoặc đăng nhập tài khoản thật.
 */
function createGuestId() {
  if (window.crypto && crypto.getRandomValues) {
    return 'g' + Array.from(crypto.getRandomValues(new Uint8Array(12)), b => b.toString(16).padStart(2, '0')).join('');
  }
  return 'g' + Math.random().toString(36).slice(2) + Date.now().toString(36);
}

function saveGuest(guest) {
  try {
    sessionStorage.setItem(STORAGE_GUEST_KEY, JSON.stringify(guest));
  } catch {
    /* sessionStorage không khả dụng */
  }
}

function getGuest() {
  try {
    const raw = sessionStorage.getItem(STORAGE_GUEST_KEY);
    if (raw) {
      const g = JSON.parse(raw);
      if (g && g.id) return g;
    }
  } catch {
    /* tạo mới bên dưới */
  }
  const guest = {
    id: createGuestId(),
    name: 'Khách trải nghiệm',
    email: '',
    height: 172,
    weight: 65,
    hand: 'Tay phải',
    level: 'Trung bình - Khá',
    goal: 'Tối ưu góc đập smash và độ ổn định khi di chuyển lên lưới',
    isGuest: true
  };
  saveGuest(guest);
  return guest;
}

function getCurrentUser() {
  return authenticatedUser;
}

function getActiveUser() {
  return authenticatedUser || getGuest();
}

function ensureGuestFallback() {
  return getActiveUser();
}

function discardGuestData() {
  let guestId = null;
  try {
    const raw = sessionStorage.getItem(STORAGE_GUEST_KEY);
    if (raw) guestId = JSON.parse(raw).id;
    sessionStorage.removeItem(STORAGE_GUEST_KEY);
  } catch {
    /* bỏ qua */
  }
  if (guestId) {
    fetch(apiUrl(`/api/guest/cleanup?guest_id=${encodeURIComponent(guestId)}`), {
      method: 'POST',
      credentials: API_BASE ? 'omit' : 'same-origin',
      keepalive: true
    }).catch(() => {});
  }
}

function startGuestHeartbeat() {
  if (authenticatedUser || guestHeartbeatTimer) return;
  const guestId = getGuest().id;
  const ping = () => {
    if (authenticatedUser) return;
    fetch(apiUrl(`/api/guest/ping?guest_id=${encodeURIComponent(guestId)}`), {
      method: 'POST',
      credentials: API_BASE ? 'omit' : 'same-origin',
      keepalive: true
    }).catch(() => {});
  };
  ping();
  guestHeartbeatTimer = setInterval(ping, 20000);
  window.addEventListener('pageshow', e => {
    if (e.persisted) ping();
  });
  window.addEventListener('pagehide', () => {
    if (!authenticatedUser && navigator.sendBeacon) {
      navigator.sendBeacon(apiUrl(`/api/guest/leaving?guest_id=${encodeURIComponent(guestId)}`));
    }
  });
}

function getApiHeaders(extra = {}) {
  const headers = { ...extra };
  const tok = getStoredToken();
  if (tok) {
    headers['Authorization'] = 'Bearer ' + tok;
  } else if (!authenticatedUser) {
    headers['X-Guest-Id'] = getGuest().id;
  }
  return headers;
}

function withGuestQuery(url) {
  if (!url.startsWith('/api/')) return url;
  let full = url;
  const tok = getStoredToken();
  if (!authenticatedUser && !tok) {
    const sep = full.includes('?') ? '&' : '?';
    full = `${full}${sep}guest_id=${encodeURIComponent(getGuest().id)}`;
  }
  return apiUrl(full);
}

function resolveMediaUrl(url) {
  if (!url) return '';
  let full = apiUrl(url);
  const tok = getStoredToken();
  if (tok && API_BASE && !full.includes('token=')) {
    const sep = full.includes('?') ? '&' : '?';
    full = `${full}${sep}token=${encodeURIComponent(tok)}`;
  }
  return full;
}

async function api(url, method = 'GET', jsonBody = null) {
  const opts = {
    method,
    credentials: API_BASE ? 'omit' : 'same-origin',
    headers: getApiHeaders(jsonBody ? { 'Content-Type': 'application/json' } : {})
  };
  if (jsonBody !== null) {
    opts.body = JSON.stringify(jsonBody);
  }
  const r = await fetch(withGuestQuery(url), opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    if (r.status === 405) {
      throw new Error('Máy chủ Python đang chạy bản cũ. Hãy tắt host_server.py (Ctrl+C) rồi chạy lại python host_server.py.');
    }
    throw new Error(data.detail || `HTTP ${r.status}`);
  }
  return data;
}

async function loadAuthUser() {
  try {
    const res = await fetch(apiUrl('/api/auth/me'), {
      credentials: API_BASE ? 'omit' : 'same-origin',
      headers: getApiHeaders(),
      cache: 'no-store'
    });
    if (res.ok) {
      const data = await res.json();
      authenticatedUser = data.authenticated ? data.user : null;
      if (!authenticatedUser) setStoredToken('');
    } else {
      authenticatedUser = null;
    }
  } catch {
    authenticatedUser = null;
  }
  renderNavbarUser();
  return authenticatedUser;
}

function getInitials(name) {
  const parts = (name || 'SV').trim().split(/\s+/);
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
}

function renderNavbarUser() {
  const wrap = document.getElementById('navUser');
  if (!wrap) return;
  const user = getCurrentUser();
  if (user) {
    wrap.innerHTML = `
      <a class="user-pill" href="profile.html">
        <span class="avatar">${escapeHtml(getInitials(user.name))}</span>
        <span>${escapeHtml(user.name)}</span>
      </a>
      <button class="btn-secondary btn-sm" onclick="logoutUser()">Đăng xuất</button>
    `;
  } else {
    wrap.innerHTML = `<a class="btn btn-accent btn-sm" href="login.html">Đăng nhập / Đăng ký</a>`;
  }
}

async function logoutUser() {
  try {
    await fetch(apiUrl('/api/auth/logout'), {
      method: 'POST',
      credentials: API_BASE ? 'omit' : 'same-origin',
      headers: getApiHeaders()
    });
  } catch {
    /* tiếp tục chuyển trang */
  }
  setStoredToken('');
  authenticatedUser = null;
  accountVideos = [];
  accountHits = [];
  window.location.href = 'login.html';
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatHitScore(scoreVal) {
  if (scoreVal === null || scoreVal === undefined || scoreVal === '') return '—';
  const num = Number(scoreVal);
  if (!Number.isFinite(num)) return '—';
  return `${num.toFixed(1)} / 100`;
}

/* ===================== ĐĂNG NHẬP & ĐĂNG KÝ (SQLITE BACKEND) ===================== */
function switchAuthTab(tab) {
  const isLogin = tab === 'login';
  document.getElementById('tabLogin').classList.toggle('active', isLogin);
  document.getElementById('tabRegister').classList.toggle('active', !isLogin);
  document.getElementById('loginForm').classList.toggle('hidden', !isLogin);
  document.getElementById('registerForm').classList.toggle('hidden', isLogin);
  showAuthMessage('', false);
}

function showAuthMessage(text, isError) {
  const el = document.getElementById('authMessage');
  if (!el) return;
  if (!text) {
    el.className = 'alert hidden';
    el.textContent = '';
    return;
  }
  el.className = 'alert ' + (isError ? 'alert-error' : 'alert-success');
  el.textContent = text;
}

async function handleRegister(e) {
  e.preventDefault();
  const name = document.getElementById('regName').value.trim();
  const email = document.getElementById('regEmail').value.trim().toLowerCase();
  const password = document.getElementById('regPassword').value;
  const confirm = document.getElementById('regConfirm').value;
  const height = Number(document.getElementById('regHeight').value);
  const weight = Number(document.getElementById('regWeight').value);
  const hand = document.getElementById('regHand').value;
  const level = document.getElementById('regLevel').value;

  if (password !== confirm) {
    showAuthMessage('Mật khẩu xác nhận không khớp.', true);
    return;
  }

  try {
    const res = await fetch(apiUrl('/api/auth/register'), {
      method: 'POST',
      credentials: API_BASE ? 'omit' : 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, email, password, height, weight, hand, level })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = res.status === 405
        ? 'Máy chủ Python đang chạy bản cũ. Hãy tắt host_server.py (Ctrl+C) và chạy lại python host_server.py!'
        : (data.detail || 'Không thể đăng ký tài khoản.');
      showAuthMessage(msg, true);
      return;
    }
    if (data.token) setStoredToken(data.token);
    authenticatedUser = data.user;
    discardGuestData();
    showAuthMessage('Đăng ký thành công! Đang chuyển tới trang hồ sơ...', false);
    setTimeout(() => {
      window.location.href = 'profile.html';
    }, 500);
  } catch (err) {
    showAuthMessage('Lỗi kết nối máy chủ (hãy kiểm tra python host_server.py đã bật chưa): ' + err.message, true);
  }
}

async function handleLogin(e) {
  e.preventDefault();
  const email = document.getElementById('loginEmail').value.trim().toLowerCase();
  const password = document.getElementById('loginPassword').value;

  try {
    const res = await fetch(apiUrl('/api/auth/login'), {
      method: 'POST',
      credentials: API_BASE ? 'omit' : 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = res.status === 405
        ? 'Máy chủ Python đang chạy bản cũ. Hãy tắt host_server.py (Ctrl+C) và chạy lại python host_server.py!'
        : (data.detail || 'Sai email hoặc mật khẩu.');
      showAuthMessage(msg, true);
      return;
    }
    if (data.token) setStoredToken(data.token);
    authenticatedUser = data.user;
    discardGuestData();
    showAuthMessage('Đăng nhập thành công! Đang chuyển hướng...', false);
    setTimeout(() => {
      window.location.href = 'profile.html';
    }, 450);
  } catch (err) {
    showAuthMessage('Lỗi kết nối máy chủ (hãy kiểm tra python host_server.py đã bật chưa): ' + err.message, true);
  }
}

async function demoLogin() {
  try {
    const res = await fetch(apiUrl('/api/auth/demo'), {
      method: 'POST',
      credentials: API_BASE ? 'omit' : 'same-origin'
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = res.status === 405
        ? 'Máy chủ Python đang chạy bản cũ. Hãy tắt host_server.py (Ctrl+C) và chạy lại python host_server.py!'
        : (data.detail || 'Không thể đăng nhập tài khoản mẫu.');
      showAuthMessage(msg, true);
      return;
    }
    if (data.token) setStoredToken(data.token);
    authenticatedUser = data.user;
    discardGuestData();
    window.location.href = 'profile.html';
  } catch (err) {
    showAuthMessage('Lỗi kết nối máy chủ (hãy kiểm tra python host_server.py đã bật chưa): ' + err.message, true);
  }
}

/* ===================== BẢNG ĐIỀU KHIỂN PHÂN TÍCH ===================== */
let latest = { detections: [] };
let lastSavedHitKey = '';
let lastSelectionKey = '';
let sessionHits = [];

function showProcessing(title, detail, showSpinner = true) {
  document.getElementById('processing').style.display = 'block';
  document.getElementById('processingTitle').textContent = title;
  document.getElementById('processingText').textContent = detail;
  const spinner = document.getElementById('processingSpinner');
  if (spinner) spinner.style.display = showSpinner ? 'block' : 'none';
  document.getElementById('selectionImage').style.display = 'none';
  document.getElementById('idleText').style.display = 'none';
}

function showIdle(text) {
  document.getElementById('processing').style.display = 'none';
  document.getElementById('selectionImage').style.display = 'none';
  document.getElementById('idleText').style.display = 'block';
  document.getElementById('idleText').textContent = text;
}

async function startSession() {
  if (!latest.pi_connected) {
    alert('Raspberry Pi đang OFFLINE (chưa kết nối). ');
    return;
  }
  try {
    await api('/api/start', 'POST');
    sessionHits = [];
    renderSessionHitsTable();
    refreshDashboard();
  } catch (e) {
    alert(e.message);
  }
}

async function stopSession() {
  try {
    const res = await api('/api/stop', 'POST');
    if (res && res.ok === false && res.message) {
      alert(res.message);
    }
    refreshDashboard();
  } catch (e) {
    alert(e.message);
  }
}

async function resetSession() {
  try {
    lastSelectionKey = '';
    await api('/api/reset', 'POST');
    refreshDashboard();
  } catch (e) {
    alert(e.message);
  }
}

async function skipFrame() {
  try {
    lastSelectionKey = '';
    await api('/api/skip-frame?count=1&mode=id_change', 'POST');
    refreshDashboard();
  } catch (e) {
    alert(e.message);
  }
}

async function pickTarget(e) {
  const img = e.currentTarget;
  const rect = img.getBoundingClientRect();
  const iw = img.naturalWidth || 1;
  const ih = img.naturalHeight || 1;
  const scale = Math.min(rect.width / iw, rect.height / ih);
  const ox = (rect.width - iw * scale) / 2;
  const oy = (rect.height - ih * scale) / 2;
  const px = (e.clientX - rect.left - ox) / scale;
  const py = (e.clientY - rect.top - oy) / scale;
  for (const d of latest.detections || []) {
    const [x1, y1, x2, y2] = d.box;
    if (px >= x1 && px <= x2 && py >= y1 && py <= y2) {
      try {
        lastSelectionKey = '';
        await api('/api/target/' + d.track_id, 'POST');
        refreshDashboard();
      } catch (err) {
        alert(err.message);
      }
      return;
    }
  }
}

function toggleHitDetails() {
  const pre = document.getElementById('hit');
  const btn = document.getElementById('toggleHitBtn');
  if (!pre || !btn) return;
  const nowHidden = pre.classList.toggle('hidden');
  btn.textContent = nowHidden ? 'HIỆN CHI TIẾT' : 'ẨN CHI TIẾT';
  btn.setAttribute('aria-expanded', String(!nowHidden));
}

function describeJointCorrection(joint, deviation) {
  const side = joint.startsWith('left_') ? 'trái' : joint.startsWith('right_') ? 'phải' : '';
  const increase = Number(deviation) < 0;
  const sideText = side ? ` bên ${side}` : '';

  const guidance = {
    left_elbow: increase
      ? 'duỗi cánh tay bên trái thoải mái hơn khi vung vợt, tránh co tay quá sớm'
      : 'co khuỷu tay bên trái tự nhiên hơn, tránh duỗi cứng tay',
    right_elbow: increase
      ? 'duỗi cánh tay bên phải thoải mái hơn khi vung vợt, tránh co tay quá sớm'
      : 'co khuỷu tay bên phải tự nhiên hơn, tránh duỗi cứng tay',
    left_shoulder: increase
      ? 'mở vai trái và nâng cánh tay lên cao hơn để tạo biên độ vung vợt tốt'
      : 'thả lỏng vai trái và thu cánh tay gần thân hơn, tránh gồng vai',
    right_shoulder: increase
      ? 'mở vai phải và nâng cánh tay lên cao hơn để tạo biên độ vung vợt tốt'
      : 'thả lỏng vai phải và thu cánh tay gần thân hơn, tránh gồng vai',
    left_hip: increase
      ? 'mở hông trái linh hoạt hơn khi xoay người'
      : 'giữ hông trái gọn và ổn định hơn khi xoay người',
    right_hip: increase
      ? 'mở hông phải linh hoạt hơn khi xoay người'
      : 'giữ hông phải gọn và ổn định hơn khi xoay người',
    left_knee: increase
      ? 'duỗi chân trái chủ động hơn khi đạp chân hoặc tiếp đất'
      : 'chùng gối trái mềm hơn để giữ thăng bằng và giảm tiếp đất cứng',
    right_knee: increase
      ? 'duỗi chân phải chủ động hơn khi đạp chân hoặc tiếp đất'
      : 'chùng gối phải mềm hơn để giữ thăng bằng và giảm tiếp đất cứng',
    trunk_lean: increase
      ? 'đưa thân người nghiêng về trước nhiều hơn một cách có kiểm soát'
      : 'giữ thân người thẳng và cân bằng hơn, tránh chúi người về trước'
  };

  return guidance[joint] || (increase
    ? `mở rộng chuyển động${sideText} một cách tự nhiên hơn`
    : `thu gọn chuyển động${sideText} và giữ tư thế ổn định hơn`);
}

function buildFallbackAngleAdvice(hitLike, stroke) {
  const strokeName = STROKE_LABELS[stroke]?.name || stroke;
  const scoreObj = hitLike.score || {};
  const overall = scoreObj.overall_score ?? hitLike.overall_score;
  const joints = Array.isArray(scoreObj.joint_details) && scoreObj.joint_details.length
    ? scoreObj.joint_details
    : Array.isArray(hitLike.joint_details) ? hitLike.joint_details : [];

  if (joints.length > 0) {
    const ranked = [...joints]
      .filter(j => j.deviation_deg != null && Math.abs(Number(j.deviation_deg)) >= 5)
      .sort((a, b) => {
        const pA = a.phase === 'hit' ? 0 : 1;
        const pB = b.phase === 'hit' ? 0 : 1;
        if (pA !== pB) return pA - pB;
        return Math.abs(Number(b.deviation_deg)) - Math.abs(Number(a.deviation_deg));
      });

    if (ranked.length > 0) {
      const phaseAdvice = {
        before_hit: 'Khi chuẩn bị đánh',
        hit: 'Lúc chạm cầu',
        after_hit: 'Sau khi đánh'
      };
      const top = ranked.slice(0, 2).map(j => {
        const phase = phaseAdvice[j.phase] || 'Trong động tác';
        return `${phase}, hãy ${describeJointCorrection(j.joint, j.deviation_deg)}`;
      });
      return `Để cải thiện ${strokeName}: ${top.join('; ')}. Tập chậm trước để quen tư thế, sau đó tăng dần tốc độ.`;
    }

    if (overall != null && Number.isFinite(Number(overall))) {
      return `Động tác ${strokeName} đang khá gần với mẫu tham chiếu. Hãy duy trì tư thế, nhịp vung vợt và điểm chạm cầu ổn định.`;
    }

    return `Đã nhận diện được tư thế ${strokeName}, nhưng chưa đủ dữ liệu để xác định điểm cần chỉnh. Hãy thử quay video rõ toàn thân hơn.`;
  }

  const anglePhases = hitLike.score?.angles_by_phase ?? hitLike.angles_by_phase;
  const hasMeasuredAngles = anglePhases && Object.values(anglePhases)
    .some(phase => phase && Object.values(phase).some(value => value != null && Number.isFinite(Number(value))));

  if (hasMeasuredAngles) {
    return `Đã phân tích tư thế ${strokeName}, nhưng chưa có mẫu tham chiếu phù hợp để đưa ra lời khuyên cụ thể. Hãy kiểm tra dữ liệu mẫu động tác.`;
  }

  return `Chưa nhìn rõ đủ các khớp ở thời điểm chạm cầu để góp ý động tác ${strokeName}. Hãy quay video sao cho thấy rõ toàn thân và không bị che khuất.`;
}

function isTechnicalAngleAdvice(text) {
  const value = String(text || '');
  return /theo góc tham chiếu|keyframe|mở\s*\/\s*tăng góc|thu gọn\s*\/\s*giảm góc|góc thêm\s*[-~]?\s*\d|\d+(?:\.\d+)?\s*°/i.test(value);
}

function getHumanFriendlyAdvice(hitLike, stroke, candidateText = '') {
  const candidate = String(candidateText || '').trim();
  if (candidate && !isTechnicalAngleAdvice(candidate)) {
    return candidate;
  }
  const fallback = buildFallbackAngleAdvice(hitLike || {}, stroke || 'smash');
  if (fallback && !isTechnicalAngleAdvice(fallback)) {
    return fallback;
  }
  const strokeName = STROKE_LABELS[stroke]?.name || stroke || 'động tác';
  return `Hãy thực hiện ${strokeName} chậm và đúng tư thế trước. Giữ cơ thể thăng bằng, phối hợp chân, thân người và tay nhịp nhàng; sau đó tăng dần tốc độ khi đã quen động tác.`;
}

async function fetchGeminiCoachAdvice(hitLike, stroke) {
  const fallback = buildFallbackAngleAdvice(hitLike, stroke);
  const scoreObj = hitLike.score || {};
  const anglesByPhase = scoreObj.angles_by_phase ?? hitLike.angles_by_phase ?? null;
  const jointDetails = scoreObj.joint_details ?? hitLike.joint_details ?? null;
  const phaseScores = scoreObj.phase_scores ?? hitLike.phase_scores ?? null;
  const overallScore = scoreObj.overall_score ?? hitLike.overall_score ?? null;

  if (!anglesByPhase && (!jointDetails || jointDetails.length === 0)) {
    return fallback;
  }

  try {
    const r = await fetch(withGuestQuery('/api/coach-advice'), {
      method: 'POST',
      credentials: API_BASE ? 'omit' : 'same-origin',
      headers: getApiHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({
        stroke,
        overall_score: overallScore,
        phase_scores: phaseScores,
        angles_by_phase: anglesByPhase,
        joint_details: jointDetails,
        hit_number: hitLike.hit_number ?? hitLike.hitNumber ?? null,
        hit_id: hitLike.hit_id ?? (Number.isInteger(hitLike.id) ? hitLike.id : null),
        frame: hitLike.frame ?? null,
        timestamp_seconds: hitLike.timestamp_seconds ?? null
      })
    });
    if (!r.ok) return fallback;
    const data = await r.json();
    return getHumanFriendlyAdvice(hitLike, stroke, data?.advice || fallback);
  } catch {
    return fallback;
  }
}

function updateHitFeedbackInState(hitKey, adviceText) {
  if (!adviceText) return;
  sessionHits = sessionHits.map(item => (item.localId === hitKey ? { ...item, feedback: adviceText } : item));
  if (document.body.dataset.page === 'dashboard') {
    renderSessionHitsTable();
  }
}

function renderSessionHitsTable() {
  const tbody = document.getElementById('sessionHitsBody');
  if (!tbody) return;
  if (!sessionHits.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted" style="text-align:center; padding:16px;">Chưa có cú đánh nào được phân tích.</td></tr>`;
    return;
  }
  tbody.innerHTML = sessionHits
    .map(h => {
      const meta = STROKE_LABELS[h.stroke] || { name: h.stroke, color: '#38bdf8' };
      const timeText = h.timestamp_seconds != null
        ? `${Number(h.timestamp_seconds).toFixed(2)}s (F${h.frame ?? '?'})`
        : h.frame != null
          ? `Frame ${h.frame}`
          : h.time;
      return `
        <tr>
          <td>#${escapeHtml(h.hit_number ?? '—')}</td>
          <td>${escapeHtml(timeText)}</td>
          <td><span class="badge" style="color:${meta.color}; border-color:${meta.color}55;">${escapeHtml(meta.name)}</span></td>
          <td><strong>${escapeHtml(formatHitScore(h.overall_score))}</strong></td>
          <td class="muted">${escapeHtml(getHumanFriendlyAdvice(h, h.stroke, h.feedback))}</td>
        </tr>
      `;
    })
    .join('');
}

function recordDetectedHitToSession(status) {
  if (!status.last_hit) return;
  const key = JSON.stringify(status.last_hit) + '|' + (status.video_name || '') + '|' + (status.session_id || '');
  if (key === lastSavedHitKey) return;
  lastSavedHitKey = key;

  const rawStroke = (
    status.last_hit.stroke ||
    status.last_hit.label ||
    status.last_hit.class_name ||
    status.last_hit.predictions?.[0]?.class ||
    'smash'
  ).toLowerCase();
  const stroke = STROKE_LABELS[rawStroke] ? rawStroke : 'smash';
  const conf = Number(
    status.last_hit.confidence ||
    status.last_hit.prob ||
    status.last_hit.predictions?.[0]?.confidence ||
    0.85
  );
  const overallScore = status.last_hit.score?.overall_score ?? status.last_hit.overall_score ?? null;
  const initialAdvice = buildFallbackAngleAdvice(status.last_hit, stroke);
  const localId = 'h_' + Date.now() + '_' + (status.last_hit.hit_number || sessionHits.length + 1);

  const hitRecord = {
    localId,
    hit_id: status.last_hit.hit_id ?? null,
    hit_number: status.last_hit.hit_number ?? (sessionHits.length + 1),
    time: new Date().toLocaleString('vi-VN'),
    video: status.video_name || 'live_session.mp4',
    frame: status.last_hit.frame ?? null,
    timestamp_seconds: status.last_hit.timestamp_seconds ?? null,
    stroke,
    confidence: conf > 1 ? conf / 100 : conf,
    overall_score: overallScore,
    angles_by_phase: status.last_hit.score?.angles_by_phase ?? null,
    joint_details: status.last_hit.score?.joint_details ?? [],
    feedback: initialAdvice
  };

  sessionHits.unshift(hitRecord);
  renderSessionHitsTable();

  fetchGeminiCoachAdvice(status.last_hit, stroke).then(advice => {
    updateHitFeedbackInState(localId, advice);
  });
}

async function refreshDashboard() {
  try {
    latest = await api('/api/status');
    const p = latest.phase;
    document.getElementById('phase').textContent = (p || 'idle').toUpperCase();
    document.getElementById('pi').textContent = latest.pi_connected ? 'ONLINE' : 'OFFLINE';
    document.getElementById('pi').className = latest.pi_connected ? 'good' : 'warning';
    document.getElementById('videoName').textContent = latest.video_name || '—';

    const cameraPanel = document.getElementById('cameraPanel');
    if (cameraPanel) cameraPanel.classList.toggle('hidden', !latest.pi_connected);
    document.getElementById('frames').textContent = `${latest.processed_frames || 0} / ${latest.video_frames || 0}`;
    document.getElementById('target').textContent = latest.target_id ?? '—';
    document.getElementById('event').textContent = latest.event || '—';

    const latestStrokeEl = document.getElementById('latestStroke');
    const latestScoreEl = document.getElementById('latestScore');
    if (latest.last_hit) {
      const rawStroke = (
        latest.last_hit.stroke ||
        latest.last_hit.predictions?.[0]?.class ||
        ''
      ).toLowerCase();
      const scoreVal = latest.last_hit.score?.overall_score ?? latest.last_hit.overall_score;
      if (latestStrokeEl) {
        latestStrokeEl.textContent = STROKE_LABELS[rawStroke]?.name || (rawStroke || '—');
      }
      if (latestScoreEl) {
        latestScoreEl.textContent = formatHitScore(scoreVal);
      }
    } else {
      if (latestStrokeEl) latestStrokeEl.textContent = '—';
      if (latestScoreEl) latestScoreEl.textContent = '—';
    }

    document.getElementById('hit').textContent = latest.last_hit ? JSON.stringify(latest.last_hit, null, 2) : 'No hit detected yet.';

    recordDetectedHitToSession(latest);

    const recording = ['recording_starting', 'recording'].includes(p);
    document.getElementById('startBtn').disabled = !['idle', 'completed', 'error'].includes(p);
    document.getElementById('stopBtn').disabled = !recording;
    const resetBtn = document.getElementById('resetBtn');
    if (resetBtn) {
      const canCancel = ['recording_starting', 'recording', 'waiting_upload', 'uploading', 'processing', 'waiting_selection'].includes(p);
      resetBtn.classList.toggle('hidden', !canCancel);
    }

    const skipControls = document.getElementById('skipControls');
    if (skipControls) {
      skipControls.classList.toggle('hidden', p !== 'waiting_selection');
    } else {
      const legacySkipBtn = document.getElementById('skipBtn');
      if (legacySkipBtn) legacySkipBtn.classList.toggle('hidden', p !== 'waiting_selection');
    }

    const progressWrap = document.getElementById('progressWrap');
    progressWrap.classList.toggle('hidden', !['processing', 'waiting_selection', 'completed'].includes(p));
    const pct = latest.progress || 0;
    document.getElementById('progressText').textContent = pct.toFixed(1) + '%';
    document.getElementById('progressBar').style.width = pct + '%';

    const img = document.getElementById('selectionImage');
    if (p === 'waiting_selection') {
      document.getElementById('screenTitle').textContent = 'Select target player';
      document.getElementById('screenHint').textContent = 'Nhấn vào khung người chơi cần phân tích. Nếu người chơi bị khuất sau người khác, hãy nhấn nút BỎ QUA ngay bên trên (hệ thống sẽ bỏ qua cho tới khi có ID người chơi mới).';
      document.getElementById('processing').style.display = 'none';
      img.style.display = 'block';
      document.getElementById('idleText').style.display = 'none';

      const selKey = `${latest.session_id || ''}_${latest.processed_frames || 0}`;
      if (selKey !== lastSelectionKey) {
        lastSelectionKey = selKey;
        img.src = resolveMediaUrl(withGuestQuery('/api/selection-frame.jpg?t=' + Date.now()));
      }
    } else {
      lastSelectionKey = '';
      if (p === 'recording_starting' || p === 'recording') {
        document.getElementById('screenTitle').textContent = 'Recording on Raspberry Pi';
        document.getElementById('screenHint').textContent = 'The Pi is recording locally. No video is being streamed to the Windows AI server.';
        showProcessing('RECORDING', 'Raspberry Pi is saving the full video locally. Press STOP & UPLOAD when the rally/session is finished.', true);
      } else if (p === 'waiting_upload' || p === 'uploading') {
        document.getElementById('screenTitle').textContent = 'Uploading video';
        document.getElementById('screenHint').textContent = 'The complete MP4 is being transferred from Raspberry Pi to Windows.';
        showProcessing(p === 'uploading' ? 'UPLOADING VIDEO' : 'WAITING FOR RASPBERRY PI', 'Please wait while the complete video is transferred to the server.', true);
      } else if (p === 'processing') {
        document.getElementById('screenTitle').textContent = 'AI video processing';
        document.getElementById('screenHint').textContent = 'The server is reading the video frame by frame. Frames without players are skipped automatically.';
        showProcessing('AI IS PROCESSING THE VIDEO', latest.event || 'YOLOv8 Pose, ByteTrack, Hit Detector and BiGRU are running on the Windows server.', true);
      } else if (p === 'completed') {
        document.getElementById('screenTitle').textContent = 'Analysis completed';
        document.getElementById('screenHint').textContent = 'The full video has been processed.';
        showProcessing('PROCESSING COMPLETED', 'The server reached the end of the video.', false);
      } else if (p === 'error') {
        document.getElementById('screenTitle').textContent = 'Processing error';
        showProcessing('ERROR', latest.error || latest.event || 'Unknown error', false);
      } else if (p === 'busy_other') {
        document.getElementById('screenTitle').textContent = 'Hệ thống đang bận';
        document.getElementById('screenHint').textContent = 'Một người dùng khác đang ghi hình hoặc phân tích. Bạn có thể bắt đầu sau khi họ hoàn tất.';
        showProcessing('HỆ THỐNG ĐANG BẬN', latest.event || 'Vui lòng chờ người dùng khác hoàn tất.', true);
      } else {
        document.getElementById('screenTitle').textContent = 'Session monitor';
        const idleMsg = latest.pi_connected
          ? 'Press START RECORDING to begin.'
          : 'Raspberry Pi đang OFFLINE ';
        showIdle(idleMsg);
        document.getElementById('screenHint').textContent = 'Pi records locally. The full video is uploaded only after STOP.';
      }
    }
  } catch (e) {
    document.getElementById('event').textContent = 'Cannot read server status: ' + e.message;
  }
}

/* ===================== TRANG HỒ SƠ & DỮ LIỆU THEO TÀI KHOẢN ===================== */
function calculateBmi(heightCm, weightKg) {
  const h = Number(heightCm) / 100;
  if (!h || !weightKg) return { value: 0, text: 'Chưa có dữ liệu', cls: 'badge-amber' };
  const bmi = Number(weightKg) / (h * h);
  if (bmi < 18.5) return { value: bmi, text: 'Thiếu cân — Nên tăng cường thể lực', cls: 'badge-amber' };
  if (bmi < 25) return { value: bmi, text: 'Thể trạng cân đối cho cầu lông', cls: 'badge-green' };
  return { value: bmi, text: 'Thừa cân nhẹ — Chú ý khớp gối khi bật nhảy', cls: 'badge-red' };
}

function renderProfile() {
  const user = ensureGuestFallback();
  const bmi = calculateBmi(user.height, user.weight);
  const hits = accountHits;

  document.getElementById('profileAvatar').textContent = getInitials(user.name);
  document.getElementById('profileName').textContent = user.name;
  document.getElementById('profileSub').textContent = user.isGuest
    ? 'Chế độ khách · Dữ liệu tạm thời sẽ tự xóa khi rời web. Đăng nhập để lưu lâu dài theo tài khoản.'
    : `${user.email} · Mục tiêu: ${user.goal || 'Nâng cao kỹ thuật cầu lông'}`;

  document.getElementById('profileLevelBadge').textContent = user.level || 'Phong trào';
  document.getElementById('profileHandBadge').textContent = user.hand || 'Tay phải';
  const bmiBadge = document.getElementById('profileBmiBadge');
  bmiBadge.textContent = `BMI: ${bmi.value.toFixed(1)}`;
  bmiBadge.className = `badge ${bmi.cls}`;

  document.getElementById('statHeight').textContent = `${user.height} cm`;
  document.getElementById('statReach').textContent = `Tầm với ước tính: ~${Math.round(user.height * 1.3)} cm`;
  document.getElementById('statWeight').textContent = `${user.weight} kg`;
  document.getElementById('statBmiText').textContent = bmi.text;
  document.getElementById('statTotalHits').textContent = String(hits.length);

  const counts = { smash: 0, drive: 0, net_shot: 0, lift: 0, block: 0 };
  let confSum = 0;
  let scoreSum = 0;
  let scoreCount = 0;
  for (const h of hits) {
    if (counts[h.stroke] !== undefined) counts[h.stroke] += 1;
    confSum += Number(h.confidence || 0.85);
    if (h.overall_score != null) {
      scoreSum += Number(h.overall_score);
      scoreCount += 1;
    }
  }
  const topStrokeKey = Object.keys(counts).sort((a, b) => counts[b] - counts[a])[0];
  document.getElementById('statTopStroke').textContent =
    hits.length > 0 ? `Chủ đạo: ${STROKE_LABELS[topStrokeKey].name}` : 'Chưa có dữ liệu';

  const avgConfPct = hits.length > 0 ? Math.min(99, Math.round((confSum / hits.length) * 100)) : 0;
  const poseScoreLabel = scoreCount > 0
    ? `${(scoreSum / scoreCount).toFixed(1)} / 100`
    : hits.length > 0
      ? `${avgConfPct} / 100`
      : '—';
  document.getElementById('statPoseScore').textContent = poseScoreLabel;

  renderStrokeBreakdown(counts, hits.length, hits);
  renderPoseAnalysis(user, counts, avgConfPct, topStrokeKey, hits);
  renderHitHistory();
  renderVideos();
}

function renderStrokeBreakdown(counts, total, hits = []) {
  const container = document.getElementById('strokeBreakdown');
  if (!container) return;
  container.innerHTML = Object.entries(STROKE_LABELS)
    .map(([key, meta]) => {
      const c = counts[key] || 0;
      const pct = total > 0 ? Math.round((c / total) * 100) : 0;
      const strokeHits = hits.filter(h => h.stroke === key);
      let note = 'Chưa có cú đánh nào được ghi nhận.';
      if (strokeHits.length > 0) {
        const avgConf = Math.round(
          (strokeHits.reduce((s, h) => s + Number(h.confidence || 0), 0) / strokeHits.length) * 100
        );
        const scored = strokeHits.filter(h => h.overall_score != null);
        if (scored.length > 0) {
          const avgScore = (
            scored.reduce((s, h) => s + Number(h.overall_score), 0) / scored.length
          ).toFixed(1);
          const label = Number(avgScore) >= 85 ? 'Rất tốt' : Number(avgScore) >= 70 ? 'Khá ổn' : 'Cần cải thiện';
          note = `Điểm góc vàng TB: ${avgScore}/100 (${label}) · Độ tin cậy AI: ${avgConf}%`;
        } else {
          note = `Độ tin cậy nhận diện TB: ${avgConf}%`;
        }
      }
      return `
        <div class="stroke-row">
          <div class="stroke-meta">
            <span><strong>${meta.name}</strong></span>
            <span>${c} cú (${pct}%)</span>
          </div>
          <div class="progress">
            <div class="bar" style="width: ${pct}%; background: ${meta.color};"></div>
          </div>
          <div class="metric-note" style="margin-top: 4px;">${note}</div>
        </div>
      `;
    })
    .join('');
}

function renderPoseAnalysis(user, counts, avgConfPct, topStrokeKey, hits = []) {
  const container = document.getElementById('poseAnalysisList');
  if (!container) return;
  const total = Object.values(counts).reduce((sum, n) => sum + n, 0);
  if (total === 0) {
    container.innerHTML = `<div class="muted" style="padding: 12px 0;">Chưa có dữ liệu dáng đánh. Hãy quay bằng Raspberry Pi 4 hoặc tải video lên để AI phân tích.</div>`;
    return;
  }

  const topMeta = STROKE_LABELS[topStrokeKey] || STROKE_LABELS.smash;
  const topHits = hits.filter(h => h.stroke === topStrokeKey);
  const topPct = Math.round((topHits.length / total) * 100);
  const topScored = topHits.filter(h => h.overall_score != null);
  const topDesc = topScored.length > 0
    ? `Chiếm ${topHits.length}/${total} cú (${topPct}%), điểm góc vàng trung bình ${(topScored.reduce((s, h) => s + Number(h.overall_score), 0) / topScored.length).toFixed(1)}/100.`
    : `Chiếm ${topHits.length}/${total} cú đánh (${topPct}%) trong các video đã phân tích.`;

  const items = [
    {
      title: 'Độ rõ nét khung xương AI',
      score: `${avgConfPct}%`,
      cls: avgConfPct >= 80 ? 'badge-green' : 'badge-amber',
      desc: `Tính trung bình từ ${total} cú đánh đã ghi nhận bằng YOLOv8 Pose và mô hình BiGRU 5-class.`
    },
    {
      title: 'Đường cầu nổi bật nhất',
      score: topMeta.name,
      cls: 'badge',
      desc: topDesc
    },
    {
      title: 'Tầm tiếp xúc cầu ước tính',
      score: `~${Math.round(user.height * 1.28)} cm`,
      cls: 'badge-green',
      desc: `Ước lượng theo chiều cao ${user.height} cm (${user.hand}). Giữ điểm chạm cầu phía trước trán để kiểm soát quỹ đạo.`
    }
  ];

  container.innerHTML = items
    .map(
      item => `
      <div class="pose-item">
        <div class="pose-head">
          <span>${item.title}</span>
          <span class="badge ${item.cls}">${item.score}</span>
        </div>
        <div class="muted">${item.desc}</div>
      </div>
    `
    )
    .join('');
}

/* ===================== PHÂN TRANG ===================== */
const HITS_PER_PAGE = 20;
const VIDEOS_PER_PAGE = 9;
let hitPage = 1;
let videoPage = 1;

function getPageItems(current, total) {
  if (total <= 3) return Array.from({ length: total }, (_, i) => i + 1);
  if (current <= 2) return [1, 2, 3, 'ellipsis'];
  const items = ['ellipsis', current - 1, current];
  if (current < total) items.push(current + 1);
  if (current + 1 < total) items.push('ellipsis');
  return items;
}

function ensurePaginationBox(containerId) {
  let box = document.getElementById(containerId);
  if (box) return box;
  let anchor = null;
  if (containerId === 'hitPagination') {
    const body = document.getElementById('hitHistoryBody');
    anchor = body ? body.closest('.table-wrap') : null;
  } else if (containerId === 'videoPagination') {
    anchor = document.getElementById('videoGrid');
  }
  if (!anchor || !anchor.parentNode) return null;
  box = document.createElement('div');
  box.id = containerId;
  box.className = 'pagination hidden';
  anchor.parentNode.insertBefore(box, anchor.nextSibling);
  return box;
}

function renderPagination(containerId, current, total, goFn) {
  const box = ensurePaginationBox(containerId);
  if (!box) return;
  if (total <= 1) {
    box.classList.add('hidden');
    box.innerHTML = '';
    return;
  }
  box.classList.remove('hidden');

  const inputId = containerId + 'Input';
  const buttons = getPageItems(current, total)
    .map(it =>
      it === 'ellipsis'
        ? '<span class="page-ellipsis">…</span>'
        : `<button type="button" class="page-btn${it === current ? ' active' : ''}" ${it === current ? 'aria-current="page"' : ''} onclick="${goFn}(${it})">${it}</button>`
    )
    .join('');

  box.innerHTML = `
    ${buttons}
    <span class="page-info">Trang ${current} / ${total}</span>
    <span class="page-jump">
      <input type="number" id="${inputId}" min="1" max="${total}" placeholder="Tìm trang..."
        onkeydown="if(event.key==='Enter'){jumpToPage('${containerId}', ${total}, '${goFn}')}">
      <button type="button" class="btn-accent btn-sm" onclick="jumpToPage('${containerId}', ${total}, '${goFn}')">Đi</button>
    </span>
  `;
}

function jumpToPage(containerId, total, goFn) {
  const input = document.getElementById(containerId + 'Input');
  if (!input) return;
  const n = parseInt(input.value, 10);
  if (!Number.isFinite(n)) return;
  window[goFn](Math.min(Math.max(n, 1), total));
}

function scrollPanelIntoView(childId) {
  const panel = document.getElementById(childId)?.closest('.panel');
  if (panel) panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function goHitPage(n) {
  hitPage = n;
  renderHitHistory();
  scrollPanelIntoView('hitHistoryBody');
}

function goVideoPage(n) {
  videoPage = n;
  renderVideos();
  scrollPanelIntoView('videoGrid');
}

function onHitFilterChange() {
  hitPage = 1;
  renderHitHistory();
}

function onVideoSearchChange() {
  videoPage = 1;
  renderVideos();
}

function getVideoDisplayName(filename) {
  const raw = String(filename || '').trim();
  if (!raw) return '—';
  const extMatch = raw.match(/(\.[a-z0-9]{2,4})$/i);
  const ext = extMatch ? extMatch[1] : '';
  let name = ext ? raw.slice(0, -ext.length) : raw;
  const piMatch = name.match(/^[0-9a-f]{32}_(.+?)_\d{8}_\d{6}_[0-9a-f]{8}$/i);
  if (piMatch) {
    name = piMatch[1];
  } else {
    name = name.replace(/_\d{8}_\d{6}(?:_[0-9a-f]{6})?$/i, '') || name;
  }
  return name + ext;
}

function getShortStrokeName(name) {
  return String(name || '').split(' (')[0].trim();
}

function renderHitHistory() {
  const tbody = document.getElementById('hitHistoryBody');
  if (!tbody) return;
  tbody.closest('table')?.classList.add('hit-history-table');
  const filter = document.getElementById('hitFilterSelect')?.value || 'all';
  const rows = accountHits.filter(h => filter === 'all' || h.stroke === filter);

  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted" style="text-align:center; padding:18px;">Chưa có dữ liệu đường cầu. Hãy quay hoặc tải video lên để bắt đầu phân tích.</td></tr>`;
    renderPagination('hitPagination', 1, 1, 'goHitPage');
    return;
  }

  const totalHitPages = Math.max(1, Math.ceil(rows.length / HITS_PER_PAGE));
  hitPage = Math.min(Math.max(hitPage, 1), totalHitPages);
  const pageRows = rows.slice((hitPage - 1) * HITS_PER_PAGE, hitPage * HITS_PER_PAGE);
  renderPagination('hitPagination', hitPage, totalHitPages, 'goHitPage');

  tbody.innerHTML = pageRows
    .map(h => {
      const meta = STROKE_LABELS[h.stroke] || { name: h.stroke, color: '#38bdf8' };
      const scoreText = formatHitScore(h.overall_score);
      let displayFeedback = h.feedback || '';
      if (
        !displayFeedback ||
        isTechnicalAngleAdvice(displayFeedback) ||
        OLD_STATIC_TIPS.has(displayFeedback)
      ) {
        displayFeedback = getHumanFriendlyAdvice(h, h.stroke, '');
      } else {
        displayFeedback = getHumanFriendlyAdvice(h, h.stroke, displayFeedback);
      }
      return `
        <tr>
          <td>${escapeHtml(h.time)}</td>
          <td><code title="${escapeHtml(h.video)}">${escapeHtml(h.video_title || getVideoDisplayName(h.video))}</code></td>
          <td><span class="badge" title="${escapeHtml(meta.name)}" style="color:${meta.color}; border-color:${meta.color}55; white-space:nowrap;">${escapeHtml(getShortStrokeName(meta.name))}</span></td>
          <td><strong>${escapeHtml(scoreText)}</strong></td>
          <td class="muted">${escapeHtml(displayFeedback)}</td>
        </tr>
      `;
    })
    .join('');
}

async function syncServerVideos() {
  try {
    const [videosRes, hitsRes] = await Promise.all([
      api('/api/videos'),
      api('/api/hits')
    ]);
    accountVideos = Array.isArray(videosRes.videos)
      ? videosRes.videos.map(v => ({
          id: String(v.id),
          title: v.title || getVideoDisplayName(v.filename),
          filename: v.filename,
          date: v.modified || 'Từ Server',
          mainStroke: v.main_stroke || 'none',
          hitCount: v.hit_count ?? 0,
          sizeMb: v.size_mb ?? 0,
          note: v.note || (v.size_mb ? `Dung lượng: ${v.size_mb} MB` : ''),
          url: resolveMediaUrl(v.url || ''),
          source: v.source || 'server'
        }))
      : [];
    accountHits = Array.isArray(hitsRes.hits) ? hitsRes.hits : [];
  } catch {
    accountVideos = [];
    accountHits = [];
  }
  renderProfile();
}

function closeAllVideoMenus() {
  document.querySelectorAll('.card-dropdown').forEach(el => el.classList.add('hidden'));
}

function toggleVideoMenu(event, menuId) {
  event.stopPropagation();
  const target = document.getElementById(menuId);
  if (!target) return;
  const isHidden = target.classList.contains('hidden');
  closeAllVideoMenus();
  if (isHidden) {
    target.classList.remove('hidden');
  }
}

function renderVideos() {
  const grid = document.getElementById('videoGrid');
  if (!grid) return;
  const q = (document.getElementById('videoSearch')?.value || '').trim().toLowerCase();

  const filtered = accountVideos.filter(
    v => !q || (v.title || '').toLowerCase().includes(q) || (v.filename || '').toLowerCase().includes(q)
  );

  if (filtered.length === 0) {
    grid.innerHTML = `<div class="muted">Chưa có video nào thuộc tài khoản này. Nhấn "+ Thêm video" hoặc quay bằng Raspberry Pi ở trang Phân tích.</div>`;
    renderPagination('videoPagination', 1, 1, 'goVideoPage');
    return;
  }

  const totalVideoPages = Math.max(1, Math.ceil(filtered.length / VIDEOS_PER_PAGE));
  videoPage = Math.min(Math.max(videoPage, 1), totalVideoPages);
  const pageVideos = filtered.slice((videoPage - 1) * VIDEOS_PER_PAGE, videoPage * VIDEOS_PER_PAGE);
  renderPagination('videoPagination', videoPage, totalVideoPages, 'goVideoPage');

  grid.innerHTML = pageVideos
    .map((v, idx) => {
      let meta = STROKE_LABELS[v.mainStroke];
      if (!meta) {
        meta = v.mainStroke === 'pending'
          ? { name: 'Đang chờ AI phân tích', color: '#fbbf24' }
          : { name: 'Chưa có cú đánh', color: '#9fb0c3' };
      }
      const playUrl = v.url || '';
      const thumbHtml = playUrl
        ? `<video src="${escapeHtml(playUrl)}" muted preload="metadata"></video>`
        : `<div class="video-placeholder">MP4 · ${escapeHtml(v.filename || 'Video luyện tập')}</div>`;
      const menuId = `video_menu_${idx}`;

      return `
        <article class="video-card">
          <div class="video-thumb">${thumbHtml}</div>
          <div class="video-body">
            <div class="video-title-row">
              <div class="video-title">${escapeHtml(v.title)}</div>
              <div class="card-menu-wrap">
                <button
                  type="button"
                  class="menu-trigger"
                  title="Tùy chọn video"
                  aria-label="Tùy chọn video"
                  onclick="toggleVideoMenu(event, '${menuId}')"
                >&#9776;</button>
                <div class="card-dropdown hidden" id="${menuId}" onclick="event.stopPropagation()">
                  <button
                    type="button"
                    class="dropdown-item"
                    onclick="openVideoDetails('${escapeHtml(v.id)}', '${escapeHtml(v.filename || '')}', '${escapeHtml(v.title)}', '${escapeHtml(playUrl)}', '${escapeHtml(v.note || '')}')"
                  >Xem chi tiết phân tích</button>
                  <button
                    type="button"
                    class="dropdown-item danger"
                    onclick="deleteVideoAndData('${escapeHtml(v.id)}', '${escapeHtml(v.filename || '')}', '${escapeHtml(v.title)}')"
                  >Gỡ video &amp; dữ liệu</button>
                </div>
              </div>
            </div>
            <div class="video-meta">
              <span>${escapeHtml(v.date || '—')}</span>
              <span class="badge" style="color:${meta.color}; border-color:${meta.color}55;">${escapeHtml(meta.name)}</span>
            </div>
            <div class="muted" style="font-size:13px;">${escapeHtml(v.note || '')}</div>
            <div class="video-actions">
              <button class="btn-accent btn-sm" style="flex:1;" onclick="openVideoPlayer('${escapeHtml(v.id)}', '${escapeHtml(v.title)}', '${escapeHtml(playUrl)}', '${escapeHtml(v.note || '')}')">Xem video</button>
            </div>
          </div>
        </article>
      `;
    })
    .join('');
}

async function openVideoDetails(videoId, filename, title, playUrl, note) {
  closeAllVideoMenus();
  const modal = document.getElementById('videoDetailsModal');
  const titleEl = document.getElementById('detailModalTitle');
  const subEl = document.getElementById('detailModalSub');
  const bodyEl = document.getElementById('detailModalBody');

  titleEl.textContent = `Chi tiết phân tích: ${title}`;
  subEl.textContent = filename || '—';
  bodyEl.innerHTML = `<div class="muted" style="padding: 18px 0;">Đang tải dữ liệu phân tích từ máy chủ...</div>`;
  modal.classList.remove('hidden');

  let serverData = null;
  if (filename) {
    try {
      serverData = await api(`/api/videos/${encodeURIComponent(filename)}/details`);
    } catch {
      serverData = null;
    }
  }

  let hitsList = [];
  let strokeCounts = { smash: 0, drive: 0, net_shot: 0, lift: 0, block: 0 };
  let avgScore = null;
  let phaseAverages = { before_hit: null, hit: null, after_hit: null };
  let sourceLabel = 'Cơ sở dữ liệu SQLite';

  if (serverData && serverData.found) {
    hitsList = serverData.hits || [];
    strokeCounts = { ...strokeCounts, ...(serverData.stroke_counts || {}) };
    avgScore = serverData.avg_overall_score;
    phaseAverages = serverData.phase_averages || phaseAverages;
    if (serverData.result_folder) {
      sourceLabel = `SQLite · ${serverData.result_folder}`;
    }
  }

  subEl.textContent = `${filename || '—'} · ${sourceLabel}`;

  const totalHits = hitsList.length;
  const topStrokeKey = Object.keys(strokeCounts).sort((a, b) => strokeCounts[b] - strokeCounts[a])[0];
  const topStrokeText = totalHits > 0 ? (STROKE_LABELS[topStrokeKey]?.name || topStrokeKey) : 'Chưa có';

  const breakdownHtml = Object.entries(STROKE_LABELS)
    .map(([key, meta]) => {
      const c = strokeCounts[key] || 0;
      const pct = totalHits > 0 ? Math.round((c / totalHits) * 100) : 0;
      return `
        <div class="stroke-row">
          <div class="stroke-meta">
            <span><strong>${meta.name}</strong></span>
            <span>${c} cú (${pct}%)</span>
          </div>
          <div class="progress">
            <div class="bar" style="width: ${pct}%; background: ${meta.color};"></div>
          </div>
        </div>
      `;
    })
    .join('');

  const phaseHtml = (phaseAverages.before_hit != null || phaseAverages.hit != null || phaseAverages.after_hit != null)
    ? `
      <div class="detail-section">
        <h4>Điểm trung bình theo giai đoạn vung vợt</h4>
        <div class="grid-3">
          <div class="metric-card">
            <div class="metric-label">Trước khi đánh</div>
            <div class="metric-value">${phaseAverages.before_hit != null ? phaseAverages.before_hit : '—'}</div>
          </div>
          <div class="metric-card">
            <div class="metric-label">Thời điểm chạm cầu</div>
            <div class="metric-value">${phaseAverages.hit != null ? phaseAverages.hit : '—'}</div>
          </div>
          <div class="metric-card">
            <div class="metric-label">Sau khi đánh</div>
            <div class="metric-value">${phaseAverages.after_hit != null ? phaseAverages.after_hit : '—'}</div>
          </div>
        </div>
      </div>
    `
    : '';

  const hitRowsHtml = totalHits === 0
    ? `<tr><td colspan="5" class="muted" style="text-align:center; padding:16px;">Video này chưa có dữ liệu cú đánh nào được AI ghi nhận.</td></tr>`
    : hitsList
        .map((h, idx) => {
          const meta = STROKE_LABELS[h.stroke] || { name: h.stroke || '—', color: '#38bdf8' };
          const timeText = h.timestamp_seconds != null
            ? `${Number(h.timestamp_seconds).toFixed(2)}s (F${h.frame ?? '?'})`
            : h.frame != null
              ? `Frame ${h.frame}`
              : '—';
          const scoreText = formatHitScore(h.overall_score);
          const adviceCellId = `detail_advice_${idx}`;
          const savedAdvice = (h.feedback || '').trim();
          const hasSavedAdvice = savedAdvice && !isTechnicalAngleAdvice(savedAdvice);
          const initialAdvice = getHumanFriendlyAdvice(h, h.stroke, savedAdvice);

          if (!hasSavedAdvice) {
            fetchGeminiCoachAdvice(h, h.stroke).then(adv => {
              const cell = document.getElementById(adviceCellId);
              if (cell && adv) cell.textContent = getHumanFriendlyAdvice(h, h.stroke, adv);
            });
          }

          return `
            <tr>
              <td>#${escapeHtml(h.hit_number ?? '—')}</td>
              <td>${escapeHtml(timeText)}</td>
              <td><span class="badge" style="color:${meta.color}; border-color:${meta.color}55;">${escapeHtml(meta.name)}</span></td>
              <td><strong>${escapeHtml(scoreText)}</strong></td>
              <td class="muted" id="${adviceCellId}">${escapeHtml(initialAdvice)}</td>
            </tr>
          `;
        })
        .join('');

  bodyEl.innerHTML = `
    <div class="grid-3">
      <div class="metric-card">
        <div class="metric-label">Tổng cú đánh</div>
        <div class="metric-value">${totalHits}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Đường cầu chủ đạo</div>
        <div class="metric-value" style="font-size: 18px;">${escapeHtml(topStrokeText)}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Điểm góc vàng TB</div>
        <div class="metric-value">${avgScore != null ? formatHitScore(avgScore) : '—'}</div>
      </div>
    </div>

    ${phaseHtml}

    <div class="detail-section">
      <h4>Phân bổ đường cầu trong video</h4>
      ${breakdownHtml}
    </div>

    <div class="detail-section">
      <h4>Danh sách từng cú đánh đã phân tích (${totalHits})</h4>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Cú</th>
              <th>Thời điểm</th>
              <th>Động tác</th>
              <th>Điểm của cú đánh</th>
              <th>Lời khuyên sửa động tác</th>
            </tr>
          </thead>
          <tbody>${hitRowsHtml}</tbody>
        </table>
      </div>
    </div>

    <div style="display: flex; justify-content: flex-end; gap: 10px; margin-top: 18px; flex-wrap: wrap;">
      <button type="button" class="btn-danger btn-sm" onclick="closeModal('videoDetailsModal'); deleteVideoAndData('${escapeHtml(videoId)}', '${escapeHtml(filename)}', '${escapeHtml(title)}')">Gỡ video &amp; dữ liệu</button>
      <button type="button" class="btn-accent btn-sm" onclick="closeModal('videoDetailsModal'); openVideoPlayer('${escapeHtml(videoId)}', '${escapeHtml(title)}', '${escapeHtml(playUrl)}', '${escapeHtml(note)}')">Xem video</button>
      <button type="button" class="btn-secondary btn-sm" onclick="closeModal('videoDetailsModal')">Đóng</button>
    </div>
  `;
}

async function deleteVideoAndData(videoId, filename, title) {
  closeAllVideoMenus();
  const displayName = title || filename || 'video này';
  const confirmed = window.confirm(
    `Bạn có chắc muốn gỡ "${displayName}" cùng toàn bộ dữ liệu phân tích (tệp MP4 trên máy chủ, thư mục kết quả và lịch sử cú đánh) không?`
  );
  if (!confirmed) return;

  if (filename) {
    try {
      await api(`/api/videos/${encodeURIComponent(filename)}`, 'DELETE');
    } catch (err) {
      alert('Không thể xóa trên máy chủ: ' + err.message);
      return;
    }
  }

  await syncServerVideos();
}

function openEditProfileModal() {
  const user = ensureGuestFallback();
  document.getElementById('editName').value = user.name || '';
  document.getElementById('editHeight').value = user.height || 172;
  document.getElementById('editWeight').value = user.weight || 65;
  document.getElementById('editHand').value = user.hand || 'Tay phải';
  document.getElementById('editLevel').value = user.level || 'Trung bình - Khá';
  document.getElementById('editGoal').value = user.goal || '';
  document.getElementById('editProfileModal').classList.remove('hidden');
}

async function saveProfileChanges(e) {
  e.preventDefault();
  const payload = {
    name: document.getElementById('editName').value.trim(),
    height: Number(document.getElementById('editHeight').value),
    weight: Number(document.getElementById('editWeight').value),
    hand: document.getElementById('editHand').value,
    level: document.getElementById('editLevel').value,
    goal: document.getElementById('editGoal').value.trim()
  };

  if (authenticatedUser) {
    try {
      const res = await api('/api/profile', 'PUT', payload);
      authenticatedUser = res.user;
    } catch (err) {
      alert('Không thể lưu hồ sơ: ' + err.message);
      return;
    }
  } else {
    const guest = getGuest();
    Object.assign(guest, payload);
    saveGuest(guest);
  }

  closeModal('editProfileModal');
  renderNavbarUser();
  renderProfile();
}

function resetUploadVideoFormState() {
  const titleInput = document.getElementById('vidTitle');
  const fileInput = document.getElementById('vidFile');
  const statusEl = document.getElementById('uploadVideoStatus');
  const submitBtn = document.getElementById('uploadVideoSubmitBtn');

  if (fileInput) fileInput.value = '';
  if (titleInput) titleInput.value = '';
  if (statusEl) {
    statusEl.className = 'alert hidden';
    statusEl.textContent = '';
  }
  if (submitBtn) {
    submitBtn.disabled = false;
    submitBtn.textContent = 'Tải lên & Phân tích AI';
  }
}

function openUploadVideoModal() {
  resetUploadVideoFormState();
  const fileInput = document.getElementById('vidFile');
  if (fileInput && !fileInput.dataset.sameFileReady) {
    fileInput.dataset.sameFileReady = '1';
    fileInput.addEventListener('click', () => {
      fileInput.value = '';
    });
    fileInput.addEventListener('change', () => {
      const titleInput = document.getElementById('vidTitle');
      const f = fileInput.files && fileInput.files[0];
      if (f && titleInput && !titleInput.value.trim()) {
        titleInput.value = f.name.replace(/\.[^/.]+$/, '');
      }
    });
  }
  document.getElementById('uploadVideoModal').classList.remove('hidden');
}

window.addEventListener('pageshow', () => {
  if (document.getElementById('uploadVideoModal')) {
    resetUploadVideoFormState();
  }
});

async function handleAddVideo(e) {
  e.preventDefault();

  const title = document.getElementById('vidTitle').value.trim();
  const fileInput = document.getElementById('vidFile');
  const file = fileInput.files && fileInput.files[0];
  const statusEl = document.getElementById('uploadVideoStatus');
  const submitBtn = document.getElementById('uploadVideoSubmitBtn');

  if (!file) return;

  if (submitBtn) {
    submitBtn.disabled = true;
    submitBtn.textContent = 'Đang tải lên...';
  }
  if (statusEl) {
    statusEl.className = 'alert alert-success';
    statusEl.textContent = 'Đang gửi video lên máy chủ AI...';
  }

  try {
    const formData = new FormData();
    formData.append('title', title);
    if (!authenticatedUser) {
      formData.append('guest_id', getGuest().id);
    }
    formData.append('file', file);

    await new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', apiUrl('/api/upload-video'), true);
      xhr.withCredentials = !API_BASE;
      const headers = getApiHeaders();
      Object.keys(headers).forEach((k) => xhr.setRequestHeader(k, headers[k]));
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && statusEl) {
          const pct = Math.round((ev.loaded / ev.total) * 100);
          statusEl.textContent = `Đang gửi video lên máy chủ AI... ${pct}%`;
        }
      };
      xhr.onload = () => {
        let data = {};
        try { data = JSON.parse(xhr.responseText || '{}'); } catch {}
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(data);
        } else {
          reject(new Error(data.detail || `HTTP ${xhr.status}`));
        }
      };
      xhr.onerror = () => reject(new Error('Mất kết nối mạng trong lúc tải video lên.'));
      xhr.send(formData);
    });

    resetUploadVideoFormState();
    window.location.href = 'index.html';
  } catch (err) {
    if (statusEl) {
      statusEl.className = 'alert alert-error';
      statusEl.textContent = 'Lỗi tải video: ' + err.message;
    } else {
      alert('Lỗi tải video: ' + err.message);
    }
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.textContent = 'Tải lên & Phân tích AI';
    }
  }
}

function openVideoPlayer(id, title, url, note) {
  const player = document.getElementById('playerElement');
  document.getElementById('playerTitle').textContent = title;
  document.getElementById('playerNote').textContent = url
    ? note
    : 'Video chưa có đường dẫn phát trực tiếp. Hãy chọn tệp MP4 hoặc quay từ Raspberry Pi 4.';
  if (url) {
    player.src = url;
    player.style.display = 'block';
  } else {
    player.removeAttribute('src');
    player.style.display = 'none';
  }
  document.getElementById('videoPlayerModal').classList.remove('hidden');
}

function closeVideoPlayer() {
  const player = document.getElementById('playerElement');
  player.pause();
  player.removeAttribute('src');
  closeModal('videoPlayerModal');
}

function closeModal(id) {
  document.getElementById(id)?.classList.add('hidden');
}

function closeModalOnBackdrop(e, id) {
  if (e.target.id === id) {
    if (id === 'videoPlayerModal') closeVideoPlayer();
    else closeModal(id);
  }
}

document.addEventListener('click', () => {
  closeAllVideoMenus();
});

let previewRequestInFlight = false;

async function updateCameraPreview() {
  const livePreview = document.getElementById('livePreview');
  const previewStatus = document.getElementById('previewStatus');
  if (!livePreview || !previewStatus || previewRequestInFlight) return;

  if (!latest.pi_connected) {
    const oldUrl = livePreview.dataset.objectUrl;
    if (oldUrl) {
      URL.revokeObjectURL(oldUrl);
      delete livePreview.dataset.objectUrl;
    }
    livePreview.removeAttribute('src');
    return;
  }

  previewRequestInFlight = true;
  try {
    const response = await fetch(
      apiUrl('/api/pi/preview.jpg?t=' + Date.now()),
      { cache: 'no-store' }
    );

    if (response.status === 204) {
      const oldUrl = livePreview.dataset.objectUrl;
      if (oldUrl) {
        URL.revokeObjectURL(oldUrl);
        delete livePreview.dataset.objectUrl;
      }
      livePreview.removeAttribute('src');

      const busyPhases = ['recording_starting', 'recording', 'waiting_upload', 'uploading'];
      previewStatus.textContent = busyPhases.includes(latest.phase)
        ? 'Preview paused during recording / upload'
        : 'Waiting for camera...';
      return;
    }

    if (!response.ok) {
      throw new Error('Preview unavailable');
    }

    const blob = await response.blob();
    const imageUrl = URL.createObjectURL(blob);
    const oldUrl = livePreview.dataset.objectUrl;

    livePreview.src = imageUrl;
    livePreview.dataset.objectUrl = imageUrl;

    if (oldUrl) {
      URL.revokeObjectURL(oldUrl);
    }

    previewStatus.textContent = 'Camera connected';
  } catch {
    previewStatus.textContent = 'Camera connection lost';
  } finally {
    previewRequestInFlight = false;
  }
}

document.addEventListener('DOMContentLoaded', async () => {
  await loadAuthUser();
  const page = document.body.dataset.page;
  if ((page === 'dashboard' || page === 'profile') && !authenticatedUser) {
    startGuestHeartbeat();
  }
  if (page === 'dashboard') {
    refreshDashboard();
    setInterval(refreshDashboard, 600);
    updateCameraPreview();
    setInterval(updateCameraPreview, 500);
  } else if (page === 'profile') {
    document.getElementById('hitFilterSelect')?.addEventListener('change', () => { hitPage = 1; renderHitHistory(); });
    document.getElementById('videoSearch')?.addEventListener('input', () => { videoPage = 1; renderVideos(); });
    renderProfile();
    await syncServerVideos();
  }
});
