const STORAGE_USERS_KEY = 'smashvision_users_v1';
const STORAGE_CURRENT_KEY = 'smashvision_current_user_v1';

const MOCK_HIT_IDS = new Set(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']);
const MOCK_VIDEO_IDS = new Set(['v1', 'v2']);
const MOCK_FILENAMES = new Set(['session_rally_01.mp4', 'session_rally_02.mp4']);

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

function createDefaultData() {
  return {
    hits: [],
    videos: []
  };
}

function getUsers() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_USERS_KEY) || '[]');
  } catch {
    return [];
  }
}

function saveUsers(users) {
  localStorage.setItem(STORAGE_USERS_KEY, JSON.stringify(users));
}

function purgeMockDataFromStorage() {
  const users = getUsers();
  let changed = false;
  for (const user of users) {
    if (Array.isArray(user.hits)) {
      const cleanedHits = user.hits.filter(
        h => !MOCK_HIT_IDS.has(h.id) && !MOCK_FILENAMES.has(h.video)
      );
      if (cleanedHits.length !== user.hits.length) {
        user.hits = cleanedHits;
        changed = true;
      }
    }
    if (Array.isArray(user.videos)) {
      const cleanedVideos = user.videos.filter(
        v => !MOCK_VIDEO_IDS.has(v.id) && !MOCK_FILENAMES.has(v.filename)
      );
      if (cleanedVideos.length !== user.videos.length) {
        user.videos = cleanedVideos;
        changed = true;
      }
    }
  }
  if (changed) {
    saveUsers(users);
  }
}

function getCurrentUserEmail() {
  return localStorage.getItem(STORAGE_CURRENT_KEY);
}

function getCurrentUser() {
  const email = getCurrentUserEmail();
  if (!email) return null;
  const users = getUsers();
  return users.find(u => u.email === email) || null;
}

function updateCurrentUser(mutator) {
  const email = getCurrentUserEmail();
  const users = getUsers();
  const idx = users.findIndex(u => u.email === email);
  if (idx === -1) return null;
  mutator(users[idx]);
  saveUsers(users);
  return users[idx];
}

function ensureGuestFallback() {
  let user = getCurrentUser();
  if (user) return user;
  const defaults = createDefaultData();
  return {
    name: 'Khách trải nghiệm',
    email: '',
    height: 172,
    weight: 65,
    hand: 'Tay phải',
    level: 'Trung bình - Khá',
    goal: 'Tối ưu góc đập smash và độ ổn định khi di chuyển lên lưới',
    hits: defaults.hits,
    videos: defaults.videos,
    isGuest: true
  };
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

function logoutUser() {
  localStorage.removeItem(STORAGE_CURRENT_KEY);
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

function handleRegister(e) {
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

  const users = getUsers();
  if (users.some(u => u.email === email)) {
    showAuthMessage('Email này đã được đăng ký. Vui lòng đăng nhập.', true);
    return;
  }

  const defaults = createDefaultData();
  const newUser = {
    name,
    email,
    password,
    height,
    weight,
    hand,
    level,
    goal: 'Cải thiện độ chính xác đường cầu và tư thế đánh',
    hits: defaults.hits,
    videos: defaults.videos
  };
  users.push(newUser);
  saveUsers(users);
  localStorage.setItem(STORAGE_CURRENT_KEY, email);
  showAuthMessage('Đăng ký thành công! Đang chuyển tới trang hồ sơ...', false);
  setTimeout(() => {
    window.location.href = 'profile.html';
  }, 600);
}

function handleLogin(e) {
  e.preventDefault();
  const email = document.getElementById('loginEmail').value.trim().toLowerCase();
  const password = document.getElementById('loginPassword').value;
  const users = getUsers();
  const found = users.find(u => u.email === email && u.password === password);
  if (!found) {
    showAuthMessage('Sai email hoặc mật khẩu.', true);
    return;
  }
  localStorage.setItem(STORAGE_CURRENT_KEY, found.email);
  showAuthMessage('Đăng nhập thành công! Đang chuyển hướng...', false);
  setTimeout(() => {
    window.location.href = 'profile.html';
  }, 500);
}

function demoLogin() {
  const demoEmail = 'demo@smashvision.vn';
  const users = getUsers();
  if (!users.some(u => u.email === demoEmail)) {
    const defaults = createDefaultData();
    users.push({
      name: 'Võ Quốc Bình',
      email: demoEmail,
      password: 'demo123',
      height: 174,
      weight: 66,
      hand: 'Tay phải',
      level: 'Trung bình - Khá',
      goal: 'Nâng tốc độ đập cầu Smash và ổn định bộ chân lên lưới',
      hits: defaults.hits,
      videos: defaults.videos
    });
    saveUsers(users);
  }
  localStorage.setItem(STORAGE_CURRENT_KEY, demoEmail);
  window.location.href = 'profile.html';
}

let latest = { detections: [] };
let lastSavedHitKey = '';
let lastSavedVideoName = '';
let lastSelectionKey = '';
let sessionHits = [];

async function api(url, method = 'GET') {
  const r = await fetch(url, { method });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
  return data;
}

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
  try {
    await api('/api/start', 'POST');
    sessionHits = [];
    renderSessionHitsTable();
  } catch (e) {
    alert(e.message);
  }
}

async function stopSession() {
  try {
    await api('/api/stop', 'POST');
  } catch (e) {
    alert(e.message);
  }
}

async function skipFrame(count = 1) {
  try {
    lastSelectionKey = '';
    await api(`/api/skip-frame?count=${encodeURIComponent(count)}`, 'POST');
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

  // Keep already-natural coaching text, but never show legacy numeric angle reports.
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
    const r = await fetch('/api/coach-advice', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        stroke,
        overall_score: overallScore,
        phase_scores: phaseScores,
        angles_by_phase: anglesByPhase,
        joint_details: jointDetails,
        hit_number: hitLike.hit_number ?? hitLike.hitNumber ?? null,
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

function updateHitFeedbackInState(hitId, adviceText) {
  if (!adviceText) return;
  sessionHits = sessionHits.map(item => (item.id === hitId ? { ...item, feedback: adviceText } : item));
  if (document.body.dataset.page === 'dashboard') {
    renderSessionHitsTable();
  }
  if (getCurrentUser()) {
    updateCurrentUser(user => {
      user.hits = (user.hits || []).map(item => (item.id === hitId ? { ...item, feedback: adviceText } : item));
    });
    if (document.body.dataset.page === 'profile') {
      renderHitHistory();
    }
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

function recordDetectedHitToUser(status) {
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
  const hitId = 'h_' + Date.now() + '_' + (status.last_hit.hit_number || sessionHits.length + 1);

  const hitRecord = {
    id: hitId,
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

  if (getCurrentUser()) {
    updateCurrentUser(user => {
      user.hits = user.hits || [];
      user.hits.unshift(hitRecord);
    });
  }

  fetchGeminiCoachAdvice(status.last_hit, stroke).then(advice => {
    updateHitFeedbackInState(hitId, advice);
  });
}

function recordCompletedVideoToUser(status) {
  if (status.phase !== 'completed' || !status.video_name || !getCurrentUser()) return;
  if (status.video_name === lastSavedVideoName) return;
  lastSavedVideoName = status.video_name;

  updateCurrentUser(user => {
    user.videos = user.videos || [];
    const videoHits = (user.hits || []).filter(h => h.video === status.video_name);
    const counts = {};
    for (const h of videoHits) {
      counts[h.stroke] = (counts[h.stroke] || 0) + 1;
    }
    const topStroke = Object.keys(counts).sort((a, b) => counts[b] - counts[a])[0]
      || (status.last_hit?.stroke || status.last_hit?.label || '').toLowerCase()
      || 'none';

    const hitCount = videoHits.length;
    const summaryNote = hitCount > 0
      ? `AI nhận diện ${hitCount} cú đánh qua ${status.processed_frames || 0} khung hình.`
      : `Đã xử lý xong ${status.processed_frames || 0} khung hình, chưa ghi nhận cú đánh rõ ràng.`;

    const existing = user.videos.find(v => v.filename === status.video_name);
    if (existing) {
      existing.mainStroke = topStroke;
      existing.hitCount = hitCount;
      existing.note = summaryNote;
      existing.url = '/uploaded_videos/' + encodeURIComponent(status.video_name);
      existing.source = 'server';
    } else {
      user.videos.unshift({
        id: 'v_' + Date.now(),
        title: status.video_name.replace(/\.mp4$/i, ''),
        filename: status.video_name,
        date: new Date().toLocaleDateString('vi-VN'),
        mainStroke: topStroke,
        hitCount,
        note: summaryNote,
        url: '/uploaded_videos/' + encodeURIComponent(status.video_name),
        source: 'server'
      });
    }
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

    recordDetectedHitToUser(latest);
    recordCompletedVideoToUser(latest);

    const recording = ['recording_starting', 'recording'].includes(p);
    document.getElementById('startBtn').disabled = !['idle', 'completed', 'error'].includes(p);
    document.getElementById('stopBtn').disabled = !recording;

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
      document.getElementById('screenHint').textContent = 'Nhấn vào khung người chơi cần phân tích. Nếu người chơi bị khuất sau người khác, hãy nhấn nút BỎ QUA ngay bên trên.';
      document.getElementById('processing').style.display = 'none';
      img.style.display = 'block';
      document.getElementById('idleText').style.display = 'none';

      const selKey = `${latest.session_id || ''}_${latest.processed_frames || 0}`;
      if (selKey !== lastSelectionKey) {
        lastSelectionKey = selKey;
        img.src = '/api/selection-frame.jpg?t=' + Date.now();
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
      } else {
        document.getElementById('screenTitle').textContent = 'Session monitor';
        showIdle('Press START RECORDING to begin.');
        document.getElementById('screenHint').textContent = 'Pi records locally. The full video is uploaded only after STOP.';
      }
    }
  } catch (e) {
    document.getElementById('event').textContent = 'Cannot read server status: ' + e.message;
  }
}

let serverVideosCache = [];
const sessionBlobUrls = {};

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
  const hits = user.hits || [];

  document.getElementById('profileAvatar').textContent = getInitials(user.name);
  document.getElementById('profileName').textContent = user.name;
  document.getElementById('profileSub').textContent = user.isGuest
    ? 'Chế độ khách · Đăng nhập để lưu lâu dài dữ liệu cá nhân'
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

function renderHitHistory() {
  const tbody = document.getElementById('hitHistoryBody');
  if (!tbody) return;
  const user = ensureGuestFallback();
  const filter = document.getElementById('hitFilterSelect')?.value || 'all';
  const rows = (user.hits || []).filter(h => filter === 'all' || h.stroke === filter);

  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted" style="text-align:center; padding:18px;">Chưa có dữ liệu đường cầu. Hãy quay hoặc tải video lên để bắt đầu phân tích.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map(h => {
      const meta = STROKE_LABELS[h.stroke] || { name: h.stroke, color: '#38bdf8' };
      const scoreText = formatHitScore(h.overall_score);
      let displayFeedback = h.feedback || '';
      if (
        !displayFeedback ||
        isTechnicalAngleAdvice(displayFeedback) ||
        OLD_STATIC_TIPS.has(displayFeedback) ||
        displayFeedback.startsWith('Nhận diện ') ||
        displayFeedback.startsWith('Điểm góc vàng') ||
        displayFeedback.startsWith('Điểm dáng:') ||
        displayFeedback.startsWith('Đập cầu chưa chuẩn') ||
        displayFeedback.startsWith('Chặn cầu chưa chắc')
      ) {
        displayFeedback = getHumanFriendlyAdvice(h, h.stroke, '');
      } else {
        displayFeedback = getHumanFriendlyAdvice(h, h.stroke, displayFeedback);
      }
      return `
        <tr>
          <td>${escapeHtml(h.time)}</td>
          <td><code>${escapeHtml(h.video)}</code></td>
          <td><span class="badge" style="color:${meta.color}; border-color:${meta.color}55;">${escapeHtml(meta.name)}</span></td>
          <td><strong>${escapeHtml(scoreText)}</strong></td>
          <td class="muted">${escapeHtml(displayFeedback)}</td>
        </tr>
      `;
    })
    .join('');
}

function isHitOfVideo(hit, filename, title) {
  const hv = String(hit.video || '').trim().toLowerCase();
  const fn = String(filename || '').trim().toLowerCase();
  const tt = String(title || '').trim().toLowerCase();
  if (!hv) return false;
  if (fn && (hv === fn || fn.endsWith('_' + hv) || hv.endsWith('_' + fn))) return true;
  if (tt && (hv === tt || hv === tt + '.mp4' || hv.startsWith(tt + '_'))) return true;
  return false;
}

function pruneOrphanHits() {
  if (!getCurrentUser()) return;
  const validFiles = new Set(serverVideosCache.map(v => String(v.filename || '').toLowerCase()));
  const user = getCurrentUser();
  for (const v of user.videos || []) {
    if (v.filename) validFiles.add(String(v.filename).toLowerCase());
  }
  let removed = 0;
  updateCurrentUser(u => {
    const before = (u.hits || []).length;
    u.hits = (u.hits || []).filter(h => {
      const hv = String(h.video || '').toLowerCase();
      if (!hv) return false;
      for (const vf of validFiles) {
        if (hv === vf || vf.endsWith('_' + hv) || hv.endsWith('_' + vf)) return true;
      }
      return false;
    });
    removed = before - u.hits.length;
  });
  if (removed > 0) {
    renderProfile();
  }
}

async function syncServerVideos() {
  try {
    const data = await api('/api/videos');
    if (Array.isArray(data.videos)) {
      serverVideosCache = data.videos.map((v, i) => ({
        id: 'srv_' + i + '_' + v.filename,
        title: v.filename.replace(/\.mp4$/i, ''),
        filename: v.filename,
        date: v.modified || 'Từ Server',
        mainStroke: 'none',
        hitCount: v.size_mb ? `${v.size_mb} MB` : 'MP4',
        note: 'Video lưu tại thư mục uploaded_videos trên Windows.',
        url: v.url || ('/uploaded_videos/' + encodeURIComponent(v.filename)),
        source: 'server'
      }));
      pruneOrphanHits();
    }
  } catch {
    serverVideosCache = [];
  }
  renderVideos();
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
  const user = ensureGuestFallback();
  const q = (document.getElementById('videoSearch')?.value || '').trim().toLowerCase();

  const merged = [...(user.videos || [])];
  for (const sv of serverVideosCache) {
    const match = merged.find(item => item.filename === sv.filename);
    if (match) {
      if (!match.url) match.url = sv.url;
    } else {
      merged.push(sv);
    }
  }

  const filtered = merged.filter(
    v => !q || (v.title || '').toLowerCase().includes(q) || (v.filename || '').toLowerCase().includes(q)
  );

  if (filtered.length === 0) {
    grid.innerHTML = `<div class="muted">Chưa có video nào. Nhấn "+ Thêm video" hoặc quay bằng Raspberry Pi ở trang Phân tích.</div>`;
    return;
  }

  grid.innerHTML = filtered
    .map((v, idx) => {
      let meta = STROKE_LABELS[v.mainStroke];
      if (!meta) {
        meta = v.mainStroke === 'pending'
          ? { name: 'Đang chờ AI phân tích', color: '#fbbf24' }
          : { name: 'Chưa có cú đánh', color: '#9fb0c3' };
      }
      const playUrl = sessionBlobUrls[v.id] || v.url || '';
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
  subEl.textContent = filename || 'Video cục bộ';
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

  const user = ensureGuestFallback();
  const localHits = (user.hits || []).filter(h => h.video === filename);

  let hitsList = [];
  let strokeCounts = { smash: 0, drive: 0, net_shot: 0, lift: 0, block: 0 };
  let avgScore = null;
  let phaseAverages = { before_hit: null, hit: null, after_hit: null };
  let sourceLabel = 'Bộ nhớ trình duyệt';

  if (serverData && serverData.found) {
    hitsList = serverData.hits || [];
    strokeCounts = { ...strokeCounts, ...(serverData.stroke_counts || {}) };
    avgScore = serverData.avg_overall_score;
    phaseAverages = serverData.phase_averages || phaseAverages;
    sourceLabel = `Thư mục kết quả: ${serverData.result_folder || 'match_results'}`;
  } else if (localHits.length > 0) {
    hitsList = localHits.map((h, i) => ({
      hit_number: localHits.length - i,
      frame: h.frame,
      timestamp_seconds: h.timestamp_seconds,
      stroke: h.stroke,
      confidence: h.confidence,
      overall_score: h.overall_score ?? null,
      angles_by_phase: h.angles_by_phase ?? null,
      joint_details: h.joint_details ?? [],
      worst_joints: [],
      feedback: h.feedback
    }));
    const scored = [];
    for (const h of hitsList) {
      if (strokeCounts[h.stroke] !== undefined) strokeCounts[h.stroke] += 1;
      if (h.overall_score != null) scored.push(Number(h.overall_score));
    }
    if (scored.length > 0) {
      avgScore = Number((scored.reduce((a, b) => a + b, 0) / scored.length).toFixed(2));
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
          const initialAdvice = getHumanFriendlyAdvice(h, h.stroke, h.feedback);

          fetchGeminiCoachAdvice(h, h.stroke).then(adv => {
            const cell = document.getElementById(adviceCellId);
            if (cell && adv) cell.textContent = getHumanFriendlyAdvice(h, h.stroke, adv);
          });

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

  if (getCurrentUser()) {
    updateCurrentUser(user => {
      user.videos = (user.videos || []).filter(
        v => v.id !== videoId && (!filename || v.filename !== filename)
      );
      user.hits = (user.hits || []).filter(h => !isHitOfVideo(h, filename, title));
    });
  }

  serverVideosCache = serverVideosCache.filter(
    v => v.id !== videoId && (!filename || v.filename !== filename)
  );
  delete sessionBlobUrls[videoId];

  renderProfile();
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

function saveProfileChanges(e) {
  e.preventDefault();
  if (!getCurrentUser()) {
    alert('Vui lòng đăng nhập hoặc đăng ký tài khoản để lưu thông tin cá nhân.');
    window.location.href = 'login.html';
    return;
  }
  updateCurrentUser(user => {
    user.name = document.getElementById('editName').value.trim();
    user.height = Number(document.getElementById('editHeight').value);
    user.weight = Number(document.getElementById('editWeight').value);
    user.hand = document.getElementById('editHand').value;
    user.level = document.getElementById('editLevel').value;
    user.goal = document.getElementById('editGoal').value.trim();
  });
  closeModal('editProfileModal');
  renderNavbarUser();
  renderProfile();
}

function openUploadVideoModal() {
  document.getElementById('uploadVideoModal').classList.remove('hidden');
}

async function handleAddVideo(e) {
  e.preventDefault();
  if (!getCurrentUser()) {
    alert('Vui lòng đăng nhập trước khi tải video phân tích.');
    window.location.href = 'login.html';
    return;
  }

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
    formData.append('file', file);

    const res = await fetch('/api/upload-video', {
      method: 'POST',
      body: formData
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }

    const savedName = data.filename || file.name;
    updateCurrentUser(user => {
      user.videos = user.videos || [];
      user.videos.unshift({
        id: 'v_' + Date.now(),
        title,
        filename: savedName,
        date: new Date().toLocaleDateString('vi-VN'),
        mainStroke: 'pending',
        hitCount: 0,
        note: 'Đang chờ AI phân tích đường cầu và dáng đánh...',
        url: data.url || ('/uploaded_videos/' + encodeURIComponent(savedName)),
        source: 'server'
      });
    });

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

  previewRequestInFlight = true;
  try {
    const response = await fetch(
      '/api/pi/preview.jpg?t=' + Date.now(),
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

document.addEventListener('DOMContentLoaded', () => {
  purgeMockDataFromStorage();
  renderNavbarUser();
  const page = document.body.dataset.page;
  if (page === 'dashboard') {
    refreshDashboard();
    setInterval(refreshDashboard, 600);
    updateCameraPreview();
    setInterval(updateCameraPreview, 500);
  } else if (page === 'profile') {
    renderProfile();
    syncServerVideos();
  }
});