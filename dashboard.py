"""
Web-based visualization dashboard for RL traffic signal control.

Serves a real-time dashboard showing:
- Live occupancy grid
- Signal phase indicator
- Queue length charts
- Decision log
- Training metrics (if available)

Usage:
    python dashboard.py
    python dashboard.py --port 8080
    
Then open http://localhost:8050 in your browser.
"""

import os
import json
import csv
import argparse
import http.server
import socketserver
import threading
from pathlib import Path

from config import (
    GRID_ROWS, GRID_COLS, PHASE_NAMES,
    TRAINING_LOG_PATH, MODEL_SAVE_DIR,
)

# The entire dashboard is served as a single self-contained HTML page
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RL Traffic Signal Control — Dashboard</title>
    <meta name="description" content="Real-time dashboard for RL-based traffic light signal control system">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0a0e17;
            --bg-secondary: #111827;
            --bg-card: #1a2332;
            --bg-card-hover: #1f2b3d;
            --border: #2a3a4e;
            --text-primary: #e8edf5;
            --text-secondary: #8a95a8;
            --text-muted: #5a6577;
            --accent-green: #10b981;
            --accent-green-glow: rgba(16, 185, 129, 0.3);
            --accent-red: #ef4444;
            --accent-red-glow: rgba(239, 68, 68, 0.3);
            --accent-blue: #3b82f6;
            --accent-orange: #f59e0b;
            --accent-purple: #8b5cf6;
            --accent-teal: #14b8a6;
            --gradient-1: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            --gradient-2: linear-gradient(135deg, #10b981 0%, #3b82f6 100%);
        }
        
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: 'Inter', -apple-system, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            overflow-x: hidden;
        }
        
        /* Header */
        .header {
            background: var(--bg-secondary);
            border-bottom: 1px solid var(--border);
            padding: 16px 32px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            backdrop-filter: blur(10px);
            position: sticky;
            top: 0;
            z-index: 100;
        }
        
        .header h1 {
            font-size: 1.25rem;
            font-weight: 600;
            background: var(--gradient-2);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        
        .header .status {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 0.85rem;
            color: var(--text-secondary);
        }
        
        .header .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--accent-green);
            animation: pulse 2s ease-in-out infinite;
        }
        
        @keyframes pulse {
            0%, 100% { opacity: 1; box-shadow: 0 0 0 0 var(--accent-green-glow); }
            50% { opacity: 0.7; box-shadow: 0 0 0 6px transparent; }
        }
        
        /* Main Layout */
        .dashboard {
            display: grid;
            grid-template-columns: 1fr 300px;
            grid-template-rows: auto auto 1fr;
            gap: 16px;
            padding: 20px 32px;
            max-width: 1600px;
            margin: 0 auto;
        }
        
        /* Cards */
        .card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 20px;
            transition: all 0.3s ease;
        }
        
        .card:hover {
            border-color: rgba(59, 130, 246, 0.3);
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        }
        
        .card-title {
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: var(--text-secondary);
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .card-title .icon {
            font-size: 1rem;
        }
        
        /* Stats Row */
        .stats-row {
            grid-column: 1 / -1;
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 16px;
        }
        
        .stat-card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            position: relative;
            overflow: hidden;
        }
        
        .stat-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: var(--gradient-2);
            opacity: 0.7;
        }
        
        .stat-value {
            font-size: 2rem;
            font-weight: 700;
            margin: 8px 0 4px;
        }
        
        .stat-label {
            font-size: 0.75rem;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        
        /* Grid Visualization */
        .grid-container {
            grid-column: 1;
        }
        
        #occupancy-grid {
            display: grid;
            grid-template-columns: repeat(GRID_COLS_PLACEHOLDER, 1fr);
            gap: 2px;
            max-width: 400px;
            margin: 0 auto;
        }
        
        .grid-cell {
            aspect-ratio: 1;
            border-radius: 3px;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.05);
            transition: all 0.3s ease;
            position: relative;
        }
        
        .grid-cell.occupied-a {
            background: var(--accent-green);
            box-shadow: 0 0 8px var(--accent-green-glow);
            border-color: var(--accent-green);
        }
        
        .grid-cell.occupied-b {
            background: var(--accent-orange);
            box-shadow: 0 0 8px rgba(245, 158, 11, 0.3);
            border-color: var(--accent-orange);
        }
        
        .grid-cell.intersection {
            background: rgba(59, 130, 246, 0.15);
            border-color: rgba(59, 130, 246, 0.2);
        }
        
        .grid-cell.intersection.green-a {
            background: rgba(16, 185, 129, 0.2);
            border-color: rgba(16, 185, 129, 0.3);
        }
        
        .grid-cell.intersection.green-b {
            background: rgba(245, 158, 11, 0.2);
            border-color: rgba(245, 158, 11, 0.3);
        }
        
        .grid-cell.waiting {
            animation: waitPulse 1s ease-in-out infinite;
        }
        
        @keyframes waitPulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.6; }
        }
        
        /* Signal Panel */
        .signal-panel {
            grid-column: 2;
            grid-row: 2 / 4;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }
        
        .signal-light {
            width: 80px;
            height: 80px;
            border-radius: 50%;
            margin: 10px auto;
            transition: all 0.5s ease;
        }
        
        .signal-light.green {
            background: var(--accent-green);
            box-shadow: 0 0 30px var(--accent-green-glow), 0 0 60px var(--accent-green-glow);
        }
        
        .signal-light.red {
            background: var(--accent-red);
            box-shadow: 0 0 30px var(--accent-red-glow), 0 0 60px var(--accent-red-glow);
        }
        
        .signal-light.yellow {
            background: var(--accent-orange);
            box-shadow: 0 0 30px rgba(245, 158, 11, 0.3);
        }
        
        .signal-label {
            text-align: center;
            font-size: 0.85rem;
            font-weight: 600;
            margin-top: 4px;
        }
        
        /* Queue Bars */
        .queue-bar-container {
            margin: 8px 0;
        }
        
        .queue-bar-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.8rem;
            margin-bottom: 4px;
        }
        
        .queue-bar-track {
            height: 8px;
            background: rgba(255, 255, 255, 0.05);
            border-radius: 4px;
            overflow: hidden;
        }
        
        .queue-bar-fill {
            height: 100%;
            border-radius: 4px;
            transition: width 0.5s ease;
        }
        
        .queue-bar-fill.dir-a {
            background: var(--accent-green);
        }
        
        .queue-bar-fill.dir-b {
            background: var(--accent-orange);
        }
        
        /* Decision Log */
        .decision-log {
            grid-column: 1;
            max-height: 350px;
            overflow-y: auto;
        }
        
        .decision-log::-webkit-scrollbar {
            width: 6px;
        }
        
        .decision-log::-webkit-scrollbar-track {
            background: transparent;
        }
        
        .decision-log::-webkit-scrollbar-thumb {
            background: var(--border);
            border-radius: 3px;
        }
        
        .log-entries {
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        
        .log-entry {
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 8px;
            padding: 12px;
            font-size: 0.8rem;
            font-family: 'JetBrains Mono', 'Fira Code', monospace;
            animation: slideIn 0.3s ease;
        }
        
        @keyframes slideIn {
            from { opacity: 0; transform: translateY(-10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .log-entry .log-time {
            color: var(--accent-purple);
            font-weight: 600;
        }
        
        .log-entry .log-phase {
            color: var(--accent-blue);
        }
        
        .log-entry .log-arrow {
            color: var(--text-muted);
        }
        
        .log-entry .log-reason {
            color: var(--text-secondary);
            font-size: 0.75rem;
            margin-top: 4px;
            display: block;
        }
        
        /* Q-Values Chart */
        .q-values {
            display: flex;
            gap: 12px;
            justify-content: center;
            margin: 12px 0;
        }
        
        .q-bar {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 4px;
        }
        
        .q-bar-visual {
            width: 40px;
            background: rgba(255, 255, 255, 0.05);
            border-radius: 4px;
            overflow: hidden;
            height: 80px;
            position: relative;
        }
        
        .q-bar-fill {
            position: absolute;
            bottom: 0;
            width: 100%;
            border-radius: 4px;
            transition: height 0.5s ease;
        }
        
        .q-bar-label {
            font-size: 0.7rem;
            color: var(--text-secondary);
        }
        
        .q-bar-value {
            font-size: 0.7rem;
            font-weight: 600;
        }
        
        /* Controls */
        .controls {
            display: flex;
            gap: 8px;
            margin-top: 12px;
            flex-wrap: wrap;
        }
        
        .btn {
            padding: 8px 16px;
            border: 1px solid var(--border);
            border-radius: 8px;
            background: var(--bg-secondary);
            color: var(--text-primary);
            font-family: 'Inter', sans-serif;
            font-size: 0.8rem;
            cursor: pointer;
            transition: all 0.2s ease;
        }
        
        .btn:hover {
            background: var(--bg-card-hover);
            border-color: var(--accent-blue);
        }
        
        .btn.active {
            background: rgba(59, 130, 246, 0.2);
            border-color: var(--accent-blue);
            color: var(--accent-blue);
        }
        
        .btn-primary {
            background: var(--gradient-2);
            border: none;
            color: white;
            font-weight: 600;
        }
        
        .btn-primary:hover {
            opacity: 0.9;
            transform: translateY(-1px);
        }
        
        /* Responsive */
        @media (max-width: 900px) {
            .dashboard {
                grid-template-columns: 1fr;
                padding: 12px;
            }
            .stats-row {
                grid-template-columns: repeat(2, 1fr);
            }
            .signal-panel {
                grid-column: 1;
                grid-row: auto;
            }
        }
    </style>
</head>
<body>
    <header class="header">
        <h1>🚦 RL Traffic Signal Control</h1>
        <div class="status">
            <div class="status-dot" id="status-dot"></div>
            <span id="status-text">Dashboard Ready</span>
        </div>
    </header>
    
    <main class="dashboard">
        <!-- Stats Row -->
        <div class="stats-row" id="stats-row">
            <div class="stat-card">
                <div class="stat-label">Total Vehicles</div>
                <div class="stat-value" id="stat-vehicles">0</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Throughput</div>
                <div class="stat-value" id="stat-throughput" style="color: var(--accent-green)">0</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Avg Queue</div>
                <div class="stat-value" id="stat-queue" style="color: var(--accent-orange)">0.0</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Phase Switches</div>
                <div class="stat-value" id="stat-switches" style="color: var(--accent-purple)">0</div>
            </div>
        </div>
        
        <!-- Occupancy Grid -->
        <div class="card grid-container">
            <div class="card-title"><span class="icon">📊</span> Occupancy Grid (20×10)</div>
            <div id="occupancy-grid"></div>
            <div class="controls" style="margin-top: 16px;">
                <button class="btn active" id="btn-sim" onclick="startSimulation()">▶ Simulate</button>
                <button class="btn" id="btn-pause" onclick="pauseSimulation()">⏸ Pause</button>
                <button class="btn" id="btn-reset" onclick="resetSimulation()">⟲ Reset</button>
                <button class="btn" onclick="setSpawnRate('low')">🚗 Low Traffic</button>
                <button class="btn active" onclick="setSpawnRate('medium')">🚗🚗 Medium</button>
                <button class="btn" onclick="setSpawnRate('high')">🚗🚗🚗 Rush Hour</button>
            </div>
        </div>
        
        <!-- Signal Panel (right sidebar) -->
        <div class="signal-panel">
            <!-- Current Phase -->
            <div class="card">
                <div class="card-title"><span class="icon">🚦</span> Current Phase</div>
                <div class="signal-light green" id="signal-light"></div>
                <div class="signal-label" id="signal-label">DIR_A_GREEN</div>
            </div>
            
            <!-- Queue Lengths -->
            <div class="card">
                <div class="card-title"><span class="icon">📏</span> Queue Lengths</div>
                <div class="queue-bar-container">
                    <div class="queue-bar-label">
                        <span>DIR_A (↓)</span>
                        <span id="queue-a-val">0</span>
                    </div>
                    <div class="queue-bar-track">
                        <div class="queue-bar-fill dir-a" id="queue-a-bar" style="width: 0%"></div>
                    </div>
                </div>
                <div class="queue-bar-container">
                    <div class="queue-bar-label">
                        <span>DIR_B (↑)</span>
                        <span id="queue-b-val">0</span>
                    </div>
                    <div class="queue-bar-track">
                        <div class="queue-bar-fill dir-b" id="queue-b-bar" style="width: 0%"></div>
                    </div>
                </div>
            </div>
            
            <!-- Q-Values -->
            <div class="card">
                <div class="card-title"><span class="icon">🧠</span> Q-Values</div>
                <div class="q-values">
                    <div class="q-bar">
                        <div class="q-bar-value" id="q-val-0">0.00</div>
                        <div class="q-bar-visual">
                            <div class="q-bar-fill" id="q-fill-0" 
                                 style="height: 50%; background: var(--accent-green)"></div>
                        </div>
                        <div class="q-bar-label">DIR_A</div>
                    </div>
                    <div class="q-bar">
                        <div class="q-bar-value" id="q-val-1">0.00</div>
                        <div class="q-bar-visual">
                            <div class="q-bar-fill" id="q-fill-1" 
                                 style="height: 50%; background: var(--accent-orange)"></div>
                        </div>
                        <div class="q-bar-label">DIR_B</div>
                    </div>
                </div>
            </div>
        </div>
        
        <!-- Decision Log -->
        <div class="card decision-log">
            <div class="card-title"><span class="icon">📋</span> Decision Log</div>
            <div class="log-entries" id="log-entries">
                <div class="log-entry">
                    <span class="log-time">[Ready]</span>
                    <span class="log-phase">Dashboard initialized. Click ▶ Simulate to start.</span>
                </div>
            </div>
        </div>
    </main>
    
    <script>
        // ========== SIMULATION ENGINE ==========
        // This runs a simplified version of the traffic simulation in the browser
        // for visualization purposes. The actual RL training runs in Python.
        
        const ROWS = GRID_ROWS_PLACEHOLDER;
        const COLS = GRID_COLS_PLACEHOLDER;
        const INTERSECTION_START = 8;
        const INTERSECTION_END = 11;
        
        let grid = Array.from({length: ROWS}, () => Array(COLS).fill(0));
        let vehicles = [];
        let nextId = 1;
        let currentPhase = 0; // 0 = DIR_A green, 1 = DIR_B green
        let phaseTimer = 0;
        let stepCount = 0;
        let totalThroughput = 0;
        let phaseSwitches = 0;
        let running = false;
        let intervalId = null;
        let spawnRate = 0.10;
        
        // Simple Q-value simulation (mimic DQN behavior)
        let qValues = [0.5, 0.5];
        
        function initGrid() {
            const container = document.getElementById('occupancy-grid');
            container.innerHTML = '';
            for (let r = 0; r < ROWS; r++) {
                for (let c = 0; c < COLS; c++) {
                    const cell = document.createElement('div');
                    cell.className = 'grid-cell';
                    cell.id = `cell-${r}-${c}`;
                    if (r >= INTERSECTION_START && r <= INTERSECTION_END) {
                        cell.classList.add('intersection');
                    }
                    container.appendChild(cell);
                }
            }
        }
        
        function spawnVehicle(approach) {
            const row = approach === 'A' ? 0 : ROWS - 1;
            const dir = approach === 'A' ? 1 : -1;
            
            // Find empty column
            const emptyCols = [];
            for (let c = 0; c < COLS; c++) {
                if (grid[row][c] === 0) emptyCols.push(c);
            }
            if (emptyCols.length === 0) return;
            
            const col = emptyCols[Math.floor(Math.random() * emptyCols.length)];
            const v = { id: nextId++, row, col, dir, approach, waitTime: 0 };
            vehicles.push(v);
            grid[row][col] = v.id;
        }
        
        function simulateStep() {
            stepCount++;
            phaseTimer++;
            let exited = 0;
            
            // Sort vehicles: closest to intersection first
            const intMid = (INTERSECTION_START + INTERSECTION_END) / 2;
            vehicles.sort((a, b) => Math.abs(a.row - intMid) - Math.abs(b.row - intMid));
            
            // Move vehicles
            for (const v of vehicles) {
                const nextRow = v.row + v.dir;
                
                // Check if exiting
                if (nextRow < 0 || nextRow >= ROWS) {
                    grid[v.row][v.col] = 0;
                    v.active = false;
                    exited++;
                    totalThroughput++;
                    continue;
                }
                
                // Check intersection signal
                let blocked = false;
                if (v.dir === 1 && v.row < INTERSECTION_START && nextRow >= INTERSECTION_START && currentPhase !== 0) {
                    blocked = true;
                }
                if (v.dir === -1 && v.row > INTERSECTION_END && nextRow <= INTERSECTION_END && currentPhase !== 1) {
                    blocked = true;
                }
                
                // Check if next cell is occupied
                if (!blocked && grid[nextRow][v.col] === 0) {
                    grid[v.row][v.col] = 0;
                    v.row = nextRow;
                    grid[v.row][v.col] = v.id;
                    v.waitTime = 0;
                } else {
                    v.waitTime++;
                }
            }
            
            // Remove exited vehicles
            vehicles = vehicles.filter(v => v.active !== false);
            
            // Spawn new vehicles
            if (vehicles.length < 40) {
                if (Math.random() < spawnRate) spawnVehicle('A');
                if (Math.random() < spawnRate) spawnVehicle('B');
            }
            
            // Simple RL-like policy: switch to direction with longer queue
            if (phaseTimer >= 5) { // Min green time
                const queueA = vehicles.filter(v => v.approach === 'A' && v.waitTime > 0).length;
                const queueB = vehicles.filter(v => v.approach === 'B' && v.waitTime > 0).length;
                
                // Simulate Q-values based on queue imbalance
                qValues[0] = 0.5 + (queueA - queueB) * 0.05 + Math.random() * 0.05;
                qValues[1] = 0.5 + (queueB - queueA) * 0.05 + Math.random() * 0.05;
                
                const bestAction = qValues[0] >= qValues[1] ? 0 : 1;
                
                if (bestAction !== currentPhase && phaseTimer >= 8) {
                    const prevPhase = currentPhase;
                    currentPhase = bestAction;
                    phaseTimer = 0;
                    phaseSwitches++;
                    
                    addLogEntry(stepCount, 
                        prevPhase === 0 ? 'DIR_A_GREEN' : 'DIR_B_GREEN',
                        currentPhase === 0 ? 'DIR_A_GREEN' : 'DIR_B_GREEN',
                        `Queue A: ${queueA}, Queue B: ${queueB}`
                    );
                }
            }
            
            updateUI();
        }
        
        function updateUI() {
            // Update grid cells
            for (let r = 0; r < ROWS; r++) {
                for (let c = 0; c < COLS; c++) {
                    const cell = document.getElementById(`cell-${r}-${c}`);
                    cell.className = 'grid-cell';
                    
                    if (r >= INTERSECTION_START && r <= INTERSECTION_END) {
                        cell.classList.add('intersection');
                        cell.classList.add(currentPhase === 0 ? 'green-a' : 'green-b');
                    }
                    
                    if (grid[r][c] > 0) {
                        const v = vehicles.find(v => v.id === grid[r][c]);
                        if (v) {
                            cell.classList.add(v.approach === 'A' ? 'occupied-a' : 'occupied-b');
                            if (v.waitTime > 2) cell.classList.add('waiting');
                        }
                    }
                }
            }
            
            // Update signal
            const light = document.getElementById('signal-light');
            const label = document.getElementById('signal-label');
            light.className = 'signal-light ' + (currentPhase === 0 ? 'green' : 'red');
            label.textContent = currentPhase === 0 ? 'DIR_A_GREEN (↓)' : 'DIR_B_GREEN (↑)';
            
            // Update queues
            const queueA = vehicles.filter(v => v.approach === 'A' && v.waitTime > 0).length;
            const queueB = vehicles.filter(v => v.approach === 'B' && v.waitTime > 0).length;
            document.getElementById('queue-a-val').textContent = queueA;
            document.getElementById('queue-b-val').textContent = queueB;
            document.getElementById('queue-a-bar').style.width = Math.min(queueA * 10, 100) + '%';
            document.getElementById('queue-b-bar').style.width = Math.min(queueB * 10, 100) + '%';
            
            // Update stats
            document.getElementById('stat-vehicles').textContent = vehicles.length;
            document.getElementById('stat-throughput').textContent = totalThroughput;
            document.getElementById('stat-queue').textContent = ((queueA + queueB) / 2).toFixed(1);
            document.getElementById('stat-switches').textContent = phaseSwitches;
            
            // Update Q-values
            for (let i = 0; i < 2; i++) {
                const norm = Math.max(0, Math.min(1, (qValues[i] - 0.2) / 0.8));
                document.getElementById(`q-val-${i}`).textContent = qValues[i].toFixed(3);
                document.getElementById(`q-fill-${i}`).style.height = (norm * 100) + '%';
            }
            
            // Update status
            document.getElementById('status-text').textContent = 
                `Step ${stepCount} | ${vehicles.length} vehicles | Phase: ${currentPhase === 0 ? 'A' : 'B'}`;
        }
        
        function addLogEntry(step, fromPhase, toPhase, reason) {
            const container = document.getElementById('log-entries');
            const entry = document.createElement('div');
            entry.className = 'log-entry';
            entry.innerHTML = `
                <span class="log-time">[Step ${step}]</span>
                <span class="log-phase">${fromPhase}</span>
                <span class="log-arrow"> → </span>
                <span class="log-phase">${toPhase}</span>
                <span class="log-reason">${reason}</span>
            `;
            container.insertBefore(entry, container.firstChild);
            
            // Keep only last 50 entries
            while (container.children.length > 50) {
                container.removeChild(container.lastChild);
            }
        }
        
        function startSimulation() {
            if (running) return;
            running = true;
            intervalId = setInterval(simulateStep, 200);
            document.getElementById('btn-sim').classList.add('active');
            document.getElementById('btn-pause').classList.remove('active');
            document.getElementById('status-dot').style.background = 'var(--accent-green)';
        }
        
        function pauseSimulation() {
            running = false;
            if (intervalId) clearInterval(intervalId);
            document.getElementById('btn-sim').classList.remove('active');
            document.getElementById('btn-pause').classList.add('active');
            document.getElementById('status-dot').style.background = 'var(--accent-orange)';
        }
        
        function resetSimulation() {
            pauseSimulation();
            grid = Array.from({length: ROWS}, () => Array(COLS).fill(0));
            vehicles = [];
            nextId = 1;
            currentPhase = 0;
            phaseTimer = 0;
            stepCount = 0;
            totalThroughput = 0;
            phaseSwitches = 0;
            qValues = [0.5, 0.5];
            document.getElementById('log-entries').innerHTML = `
                <div class="log-entry">
                    <span class="log-time">[Reset]</span>
                    <span class="log-phase">Simulation reset. Click ▶ to start.</span>
                </div>
            `;
            updateUI();
        }
        
        function setSpawnRate(level) {
            const rates = { low: 0.05, medium: 0.10, high: 0.20 };
            spawnRate = rates[level] || 0.10;
            addLogEntry(stepCount, '-', '-', `Spawn rate changed to ${level} (${spawnRate})`);
        }
        
        // Initialize
        initGrid();
        updateUI();
    </script>
</body>
</html>"""


def generate_html():
    """Generate the dashboard HTML with correct grid dimensions."""
    html = DASHBOARD_HTML
    html = html.replace("GRID_ROWS_PLACEHOLDER", str(GRID_ROWS))
    html = html.replace("GRID_COLS_PLACEHOLDER", str(GRID_COLS))
    return html


class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    """Custom HTTP handler to serve the dashboard."""
    
    def __init__(self, *args, html_content="", **kwargs):
        self.html_content = html_content
        super().__init__(*args, **kwargs)
    
    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(self.html_content.encode("utf-8"))
        elif self.path == "/api/metrics" and os.path.exists(TRAINING_LOG_PATH):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            data = load_training_metrics()
            self.wfile.write(json.dumps(data).encode())
        else:
            self.send_response(404)
            self.end_headers()
    
    def log_message(self, format, *args):
        """Suppress default request logging."""
        pass


def load_training_metrics():
    """Load training metrics from CSV for API endpoint."""
    if not os.path.exists(TRAINING_LOG_PATH):
        return {"error": "No training log found"}
    
    data = {"episodes": [], "rewards": [], "throughputs": [], "queues": []}
    with open(TRAINING_LOG_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data["episodes"].append(float(row.get("episode", 0)))
            data["rewards"].append(float(row.get("reward", 0)))
            data["throughputs"].append(float(row.get("throughput", 0)))
            data["queues"].append(float(row.get("avg_queue", 0)))
    return data


def run_dashboard(port: int = 8050):
    """Start the dashboard web server."""
    html = generate_html()
    
    # Save HTML for reference
    html_path = os.path.join(os.path.dirname(__file__), "dashboard.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    
    handler = lambda *args, **kwargs: DashboardHandler(
        *args, html_content=html, **kwargs
    )
    
    with socketserver.TCPServer(("", port), handler) as httpd:
        print(f"\n  🌐 Dashboard running at: http://localhost:{port}")
        print(f"     Press Ctrl+C to stop\n")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n  Dashboard stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RL Traffic Dashboard")
    parser.add_argument("--port", type=int, default=8050, help="Port number")
    args = parser.parse_args()
    run_dashboard(args.port)
