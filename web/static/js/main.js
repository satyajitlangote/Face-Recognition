/**
 * Frontend JavaScript controller for Face Recognition Web Dashboard.
 */

// Tab Navigation
function switchTab(tabId) {
    document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.nav-btn').forEach(el => el.classList.remove('active'));

    const targetTab = document.getElementById(tabId);
    if (targetTab) {
        targetTab.classList.add('active');
    }

    event.currentTarget.classList.add('active');

    // Trigger specific fetches when tabs activate
    if (tabId === 'attendance-tab') {
        filterLogs();
    } else if (tabId === 'users-tab') {
        fetchUsers();
    }
}

// Toggle Photo Upload Input
function togglePhotoInput() {
    const isFile = document.querySelector('input[name="img-source"]:checked').value === 'file';
    const group = document.getElementById('file-input-group');
    group.style.display = isFile ? 'block' : 'none';
}

// Fetch Today's Stats
async function fetchStats() {
    try {
        const res = await fetch('/api/stats');
        const data = await res.json();
        document.getElementById('stat-present').innerText = data.total_present || 0;
        document.getElementById('stat-total').innerText = data.total_registered || 0;
        document.getElementById('stat-rate').innerText = `${data.attendance_percentage || 0}%`;
    } catch (e) {
        console.error('Error fetching stats:', e);
    }
}

// Fetch Recent Check-ins
async function fetchRecentAttendance() {
    try {
        const res = await fetch('/api/attendance');
        const data = await res.json();
        const container = document.getElementById('recent-logs-list');

        if (!data.logs || data.logs.length === 0) {
            container.innerHTML = '<div class="empty-state">No recent check-ins recorded yet today.</div>';
            return;
        }

        container.innerHTML = data.logs.slice(0, 8).map(log => `
            <div class="recent-item">
                <div>
                    <div class="recent-name">${escapeHtml(log.person_name)}</div>
                    <div class="recent-meta">${escapeHtml(log.person_code)} • ${log.timestamp}</div>
                </div>
                <span class="badge badge-success">${log.status}</span>
            </div>
        `).join('');
    } catch (e) {
        console.error('Error fetching recent attendance:', e);
    }
}

// Filter and Populate Attendance Table
async function filterLogs() {
    const query = document.getElementById('search-attendance').value.trim();
    const dateVal = document.getElementById('date-attendance').value.trim();

    let url = '/api/attendance?';
    if (query) url += `query=${encodeURIComponent(query)}&`;
    if (dateVal) url += `date=${encodeURIComponent(dateVal)}`;

    try {
        const res = await fetch(url);
        const data = await res.json();
        const tbody = document.getElementById('attendance-table-body');

        if (!data.logs || data.logs.length === 0) {
            tbody.innerHTML = '<tr><td colspan="7" class="text-center">No attendance logs found matching filters.</td></tr>';
            return;
        }

        tbody.innerHTML = data.logs.map(log => {
            const conf = log.confidence > 0 ? `${Math.round(log.confidence * 100)}%` : '--';
            return `
                <tr>
                    <td>#${log.id}</td>
                    <td><strong>${escapeHtml(log.person_code)}</strong></td>
                    <td>${escapeHtml(log.person_name)}</td>
                    <td>${log.date_str}</td>
                    <td>${log.timestamp}</td>
                    <td><span class="badge badge-success">${log.status}</span></td>
                    <td>${conf}</td>
                </tr>
            `;
        }).join('');
    } catch (e) {
        console.error('Error filtering logs:', e);
    }
}

function clearFilters() {
    document.getElementById('search-attendance').value = '';
    document.getElementById('date-attendance').value = '';
    filterLogs();
}

// Fetch Enrolled Persons
async function fetchUsers() {
    try {
        const res = await fetch('/api/persons');
        const data = await res.json();
        const container = document.getElementById('users-container');

        if (!data.persons || data.persons.length === 0) {
            container.innerHTML = '<div class="empty-state">No enrolled persons found in database. Go to "Register New Person" tab to add one!</div>';
            return;
        }

        container.innerHTML = data.persons.map(p => `
            <div class="user-card">
                <div class="user-avatar" style="display:flex; align-items:center; justify-content:center; font-size:2rem; background:#334155;">
                    👤
                </div>
                <div class="user-name">${escapeHtml(p.name)}</div>
                <div class="user-role">${escapeHtml(p.role || 'Member')}</div>
                <div class="user-meta">${escapeHtml(p.person_code)} ${p.department ? '• ' + escapeHtml(p.department) : ''}</div>
                <button class="btn btn-secondary btn-sm" onclick="deleteUser(${p.id}, '${escapeHtml(p.name)}')">🗑 Delete</button>
            </div>
        `).join('');
    } catch (e) {
        console.error('Error fetching users:', e);
    }
}

// Delete Person
async function deleteUser(personId, personName) {
    if (!confirm(`Are you sure you want to delete ${personName}? This will remove all their face embeddings and logs.`)) {
        return;
    }

    try {
        const res = await fetch(`/api/persons/${personId}`, { method: 'DELETE' });
        const data = await res.json();
        if (data.success) {
            fetchUsers();
            fetchStats();
        } else {
            alert('Error deleting user: ' + (data.error || 'Unknown error'));
        }
    } catch (e) {
        alert('Request failed: ' + e);
    }
}

// Handle Face Enrollment Submission
async function handleRegistration(e) {
    e.preventDefault();
    const form = document.getElementById('register-form');
    const feedback = document.getElementById('reg-feedback');
    const submitBtn = document.getElementById('btn-submit-reg');

    const formData = new FormData(form);
    submitBtn.disabled = true;
    submitBtn.innerText = 'Processing Face Model...';
    feedback.className = 'feedback-msg';
    feedback.style.display = 'none';

    try {
        const res = await fetch('/api/register', {
            method: 'POST',
            body: formData,
        });
        const data = await res.json();

        if (data.success) {
            feedback.className = 'feedback-msg success show';
            feedback.innerText = `✓ Successfully registered ${data.name} (ID #${data.person_id})! Face model updated.`;
            form.reset();
            togglePhotoInput();
            fetchStats();
        } else {
            feedback.className = 'feedback-msg error show';
            feedback.innerText = `⚠ Registration failed: ${data.error || 'Unknown error'}`;
        }
    } catch (err) {
        feedback.className = 'feedback-msg error show';
        feedback.innerText = `⚠ Network / server error: ${err}`;
    } finally {
        submitBtn.disabled = false;
        submitBtn.innerText = '✓ Enroll & Save Face Profile';
    }
}

function escapeHtml(str) {
    if (!str) return '';
    return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#039;');
}

// Periodic update loop
fetchStats();
fetchRecentAttendance();
setInterval(() => {
    // Only poll if live tab is visible
    if (document.getElementById('live-tab').classList.contains('active')) {
        fetchStats();
        fetchRecentAttendance();
    }
}, 4000);
