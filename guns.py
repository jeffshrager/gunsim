# Grid Gunfight Simulator - Parameter Scanning Version with Individual Skills and Smart Logging
"""
Grid Gunfight Simulator — PARAMETER SCANNING build with INDIVIDUAL SKILLS and SMART LOGGING
------------------------------------
- B ALWAYS placed in corner with obstacles (bunker setup)
- B shoots immediately (first-mover advantage)
- Added P_ID parameter for identification accuracy
- Individual skill levels for each agent (separate DIST_SLOPE per agent)
- Smart logging that auto-disables for large runs
- Automatic parameter scanning for ranges, fixed values for scalars
- Results output to gun_results/timestamp_guns.tsv
"""

from __future__ import annotations
import random, math, json, os
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Set, Union
from itertools import product

# ----------------------
# Parameters - Edit these before running
# ----------------------
GRID_SIZE = 10
N_AGENTS = [2,2,10]
N_OBSTACLES = 12
RUNS_PER_COMBINATION = 500  # Number of runs to average for each parameter combination
SEED = 42

# Shooting parameters
COVER_HIT_PROB = 0.2 # [from, step, to]
MIN_HIT_PROB = 0.05               # scalar - fixed value

# Skill parameters (individual DIST_SLOPE for each agent)
G_SKILL_MEAN = [0.0, 0.2, 1.0]               # Mean DIST_SLOPE for good guys (higher = worse accuracy)
G_SKILL_SD = 0.001                 # Standard deviation of good guy skills  
B_SKILL = [0.0, 0.2, 1.0]                    # DIST_SLOPE for bad guy (usually very skilled)

# Loop parameters
MAX_TICKS = 500

# Identification behavior
CHECK_DELAY_MAX = 3
P_ID = 1.0  # [from, step, to] - scan identification accuracy

# Logging control
ENABLE_LOGGING = True  # Set to False to disable detailed logging

@dataclass
class Agent:
    id: str
    x: int
    y: int
    alive: bool = True
    role: str = "G"
    has_triggered: bool = False
    dest: Optional[Tuple[int,int]] = None
    convinced: bool = False
    checked_friends: Set[str] = field(default_factory=set)
    check_start_tick: Optional[int] = None
    started_checking: bool = False
    skill_level: float = 0.0  # Individual DIST_SLOPE (accuracy falloff per distance)

@dataclass
class World:
    size: int
    obstacles: Set[Tuple[int,int]]
    agents: Dict[str, Agent]
    tick: int = 0
    b_started: bool = False
    verbose: bool = False
    log_file: Optional[object] = None
    logging_enabled: bool = True

    def in_bounds(self, x:int, y:int) -> bool:
        return 0 <= x < self.size and 0 <= y < self.size

    def is_empty(self, x:int, y:int) -> bool:
        return self.in_bounds(x,y) and (x,y) not in self.obstacles and not any(a.alive and a.x==x and a.y==y for a in self.agents.values())

def logger(world: World, msg: str, force: bool = False):
    """Centralized logging function that respects logging settings"""
    if force or (world.log_file and getattr(world, 'logging_enabled', True)):
        world.log_file.write(f"Tick {world.tick}: {msg}\n")
        world.log_file.flush()

def log_event(world: World, msg: str):
    """Log event to file and optionally print if verbose"""
    logger(world, msg)
    if getattr(world, "verbose", False):
        print(f"Tick {world.tick}: {msg}")

def debug(world: World, msg: str):
    """Same as log_event for backward compatibility"""
    log_event(world, msg)

def manhattan(a:Tuple[int,int], b:Tuple[int,int]) -> int:
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def bresenham_los(a:Tuple[int,int], b:Tuple[int,int]) -> List[Tuple[int,int]]:
    (x0,y0),(x1,y1) = a,b
    dx = abs(x1-x0)
    dy = -abs(y1-y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x,y = x0,y0
    cells = []
    while (x,y)!=(x1,y1):
        e2 = 2*err
        if e2 >= dy:
            err += dy; x += sx
        if e2 <= dx:
            err += dx; y += sy
        if (x,y)!=(x1,y1):
            cells.append((x,y))
    return cells

def los_blocked(world:World, a:Tuple[int,int], b:Tuple[int,int]) -> bool:
    for cell in bresenham_los(a,b):
        if cell in world.obstacles:
            return True
    return False

def in_cover_cell(world: World, x:int, y:int) -> bool:
    if not world.in_bounds(x,y) or (x,y) in world.obstacles:
        return False
    for nx,ny in [(x+1,y),(x-1,y),(x,y+1),(x,y-1)]:
        if (nx,ny) in world.obstacles:
            return True
    return False

def p_hit(world:World, shooter:Agent, target:Agent, params: Dict) -> float:
    if not shooter.alive or not target.alive:
        return 0.0
    dist = manhattan((shooter.x, shooter.y), (target.x, target.y))
    base = max(0.0, 1.0 - shooter.skill_level * dist)  # Use shooter's individual skill level
    blocked = los_blocked(world, (shooter.x, shooter.y), (target.x, target.y))
    target_in_cover = in_cover_cell(world, target.x, target.y)
    ph = (params['COVER_HIT_PROB'] if (blocked or target_in_cover) else 1.0) * base
    return max(params['MIN_HIT_PROB'], ph)

def get_b(world: World) -> Optional[Agent]:
    return world.agents.get('B')

def neighbors4(world:World, x:int, y:int) -> List[Tuple[int,int]]:
    cand = [(x+1,y),(x-1,y),(x,y+1),(x,y-1)]
    return [(cx,cy) for (cx,cy) in cand if world.in_bounds(cx,cy)]

def nearest_cover_cell(world:World, start:Tuple[int,int]) -> Optional[Tuple[int,int]]:
    from collections import deque
    visited = set([start])
    q = deque([start])
    while q:
        cx,cy = q.popleft()
        if world.is_empty(cx,cy) and any((nx,ny) in world.obstacles for (nx,ny) in neighbors4(world,cx,cy)):
            return (cx,cy)
        for nx,ny in neighbors4(world,cx,cy):
            if (nx,ny) not in visited and world.is_empty(nx,ny):
                visited.add((nx,ny))
                q.append((nx,ny))
    return None

def step_toward(world:World, src:Tuple[int,int], dest:Tuple[int,int]) -> Tuple[int,int]:
    if dest is None or src==dest:
        return src
    sx,sy = src; dx,dy = dest
    options = []
    if dx>sx: options.append((sx+1,sy))
    if dx<sx: options.append((sx-1,sy))
    if dy>sy: options.append((sx,sy+1))
    if dy<sy: options.append((sx,sy-1))
    options = [o for o in options if world.in_bounds(*o) and world.is_empty(*o)]
    if options:
        return random.choice(options)
    any_empty = [n for n in neighbors4(world,sx,sy) if world.is_empty(*n)]
    return random.choice(any_empty) if any_empty else src

# ----------------------
# Triggering & movement
# ----------------------
def b_start_shooting(world: World, b: Agent, params: Dict):
    """B starts shooting immediately - no need to wait for adjacency to obstacles"""
    if world.b_started:
        return
    
    b.has_triggered = True
    world.b_started = True
    log_event(world, f"B starts shooting from corner position ({b.x},{b.y}) with skill_level={b.skill_level}")
    
    # Initialize Gs' response - they start checking for the shooter with delay
    live_gs = [a for a in world.agents.values() if a.alive and a.role=='G']
    for g in live_gs:
        g.has_triggered = True
        g.dest = nearest_cover_cell(world,(g.x,g.y))
        delay = random.randint(0, params['CHECK_DELAY_MAX'])
        g.check_start_tick = world.tick + delay
        g.started_checking = False
        log_event(world, f"{g.id} triggered by gunfire, seeking cover at {g.dest}, will start checking in {delay} ticks")

def do_moves(world: World, params: Dict):
    b = get_b(world)
    if b is None or not b.alive:
        return
    
    # B starts shooting immediately (first mover advantage)
    if not world.b_started:
        b_start_shooting(world, b, params)
    
    # Agents move toward their assigned cover
    for a in world.agents.values():
        if not a.alive or a.dest is None: 
            continue
        old_pos = (a.x, a.y)
        nx,ny = step_toward(world,(a.x,a.y),a.dest)
        a.x,a.y = nx,ny
        if (a.x, a.y) != old_pos:
            log_event(world, f"{a.id} moves from {old_pos} to ({a.x},{a.y})")
        if (a.x,a.y)==a.dest:
            a.dest = None
            log_event(world, f"{a.id} reaches cover destination")

# ----------------------
# Identification logic
# ----------------------
def current_shooters(world: World) -> List[Agent]:
    shooters = []
    b = get_b(world)
    if b is None or not b.alive:
        return shooters
    if world.b_started:
        shooters.append(b)
    shooters.extend(a for a in world.agents.values()
                    if a.alive and a.role == 'G' and a.convinced and world.b_started)
    return shooters

def verify_shooters(world: World, params: Dict):
    """Each eligible G (after personal delay) checks exactly ONE shooter this tick."""
    shooters = current_shooters(world)
    if not shooters:
        return
    for g in (a for a in world.agents.values()
              if a.alive and a.role == 'G' and not a.convinced
              and a.check_start_tick is not None
              and world.tick >= a.check_start_tick):
        if not g.started_checking:
            g.started_checking = True
            log_event(world, f"{g.id} begins checking for the shooter")
        # recompute shooters now to include fresh convinced Gs
        shooters_now = current_shooters(world)
        cands = [s for s in shooters_now if s.id != g.id and s.id not in g.checked_friends]
        if not cands:
            cands = [s for s in shooters_now if s.id != g.id]
            if not cands:
                continue
        target = min(cands, key=lambda s: manhattan((g.x,g.y),(s.x,s.y)))
        g.checked_friends.add(target.id)
        
        # Check if identification is successful using P_ID
        if random.random() < params['P_ID']:
            # Correct identification
            if target.role == 'B':
                g.convinced = True
                log_event(world, f"{g.id} correctly identifies {target.id} as B and starts shooting")
            else:
                log_event(world, f"{g.id} correctly identifies {target.id} as G (no action)")
        else:
            # Misidentification
            if target.role == 'B':
                log_event(world, f"{g.id} misidentifies B as G (missed opportunity)")
            else:
                log_event(world, f"{g.id} misidentifies G {target.id} as B (false positive)")

# ----------------------
# Combat & rendering
# ----------------------
def pick_targets(world: World) -> Dict[str, str]:
    targets = {}
    agents = [a for a in world.agents.values() if a.alive]
    b = get_b(world)
    if b is None or not b.alive:
        return targets
    goods = [a for a in agents if a.role == 'G']
    
    # Gs shoot B only if convinced
    if world.b_started and b.alive:
        for g in goods:
            if g.convinced:
                targets[g.id] = b.id

    # B shoots nearest live G once started
    if world.b_started and b.alive and goods:
        nearest = min(goods, key=lambda g: manhattan((b.x,b.y),(g.x,g.y)))
        targets[b.id] = nearest.id
    return targets

def resolve_shots(world:World, targets:Dict[str,str], params: Dict):
    # Log all shooting attempts
    for shooter_id, target_id in targets.items():
        shooter = world.agents[shooter_id]
        target = world.agents[target_id]
        if not (shooter.alive and target.alive):
            continue
        hit_prob = p_hit(world, shooter, target, params)
        dist = manhattan((shooter.x, shooter.y), (target.x, target.y))
        in_cover = in_cover_cell(world, target.x, target.y)
        log_event(world, f"{shooter_id} shoots at {target_id} (dist={dist}, target_in_cover={in_cover}, hit_prob={hit_prob:.3f})")
    
    # Simultaneous resolution
    hits = []
    for shooter_id, target_id in targets.items():
        shooter = world.agents[shooter_id]
        target = world.agents[target_id]
        if not (shooter.alive and target.alive):
            continue
        if random.random() < p_hit(world, shooter, target, params):
            hits.append(target_id)
    
    # Apply hits and log results
    for tid in set(hits):
        world.agents[tid].alive = False
        log_event(world, f"{tid} is HIT and killed")

# ----------------------
# Setup function
# ----------------------
def setup_world(params: Dict) -> World:
    """Set up world with B always in corner with obstacles"""
    size = params['GRID_SIZE']
    n_obstacles = params['N_OBSTACLES']
    n_agents = params['N_AGENTS']
    
    # Place obstacles
    obstacles: Set[Tuple[int,int]] = set()
    
    # ALWAYS place B in corner with bunker setup
    bx, by = size - 1, size - 1  # Bottom-right corner
    
    # Create L-shaped bunker around B
    corner_blockers = {
        (bx - 1, by),      # Left of B
        (bx, by - 1),      # Above B  
        (bx - 1, by - 1)   # Diagonal from B
    }
    
    # Add corner blockers to obstacles
    for blocker in corner_blockers:
        if 0 <= blocker[0] < size and 0 <= blocker[1] < size:
            obstacles.add(blocker)
    
    # Add remaining random obstacles
    while len(obstacles) < n_obstacles:
        x = random.randrange(size)
        y = random.randrange(size)
        # Don't place obstacles on B's position
        if (x, y) != (bx, by):
            obstacles.add((x, y))
    
    # Create agents
    agents: Dict[str, Agent] = {}
    
    # Place B in corner with specified skill level
    agents['B'] = Agent('B', bx, by, True, 'B', skill_level=params['B_SKILL'])
    
    # Place Gs randomly (avoiding obstacles and B's position) with skill variation
    i = 1
    while len(agents) < n_agents:
        x = random.randrange(size)
        y = random.randrange(size)
        if (x,y) in obstacles or (x,y) == (bx,by):
            continue
        
        # Assign skill level from normal distribution
        skill = max(0.0, random.gauss(params['G_SKILL_MEAN'], params['G_SKILL_SD']))
        agents[f'G{i}'] = Agent(f'G{i}', x, y, True, 'G', skill_level=skill)
        i += 1
    
    world = World(size, obstacles, agents)
    
    # Log initial setup (world.log_file will be set later)
    return world

# ----------------------
# Run single simulation
# ----------------------
def run_once(params: Dict, seed: int, log_file=None, logging_enabled=True) -> Dict:
    random.seed(seed)
    
    world = setup_world(params)
    world.verbose = False  # Set to True for debugging
    world.log_file = log_file
    world.logging_enabled = logging_enabled
    
    # Log initial setup
    if log_file and logging_enabled:
        logger(world, f"=== SIMULATION START (seed={seed}) ===", force=True)
        logger(world, f"Parameters: {params}", force=True)
        logger(world, f"Grid size: {world.size}x{world.size}", force=True)
        logger(world, f"Obstacles at: {sorted(world.obstacles)}", force=True)
        logger(world, "=== AGENT CREATION ===", force=True)
        for agent_id, agent in world.agents.items():
            logger(world, f"{agent_id}: role={agent.role}, pos=({agent.x},{agent.y}), skill_level={agent.skill_level:.4f}", force=True)
        logger(world, "=== SIMULATION BEGIN ===", force=True)

    # Main loop
    while world.tick < params['MAX_TICKS']:
        world.tick += 1
        do_moves(world, params)

        if world.b_started:
            verify_shooters(world, params)

        targets = pick_targets(world)
        if targets:
            log_event(world, f"Targets chosen: {targets}")
        resolve_shots(world, targets, params)

        b_alive = world.agents['B'].alive
        live_gs = [a for a in world.agents.values() if a.role=='G' and a.alive]
        if not b_alive or not live_gs:
            break

    # Log final state
    if log_file and logging_enabled:
        logger(world, f"=== SIMULATION END (tick={world.tick}) ===", force=True)
        logger(world, f"B alive: {world.agents['B'].alive}", force=True)
        logger(world, f"Gs alive: {len([a for a in world.agents.values() if a.role=='G' and a.alive])}", force=True)
        logger(world, f"Gs dead: {len([a for a in world.agents.values() if a.role=='G' and not a.alive])}", force=True)
        logger(world, "", force=True)

    stats = {
        'ticks': world.tick,
        'b_alive': world.agents['B'].alive,
        'g_alive': sum(1 for a in world.agents.values() if a.role=='G' and a.alive),
        'g_dead': sum(1 for a in world.agents.values() if a.role=='G' and not a.alive),
        'b_started': world.b_started,
    }
    return stats

# ----------------------
# Parameter expansion and main execution
# ----------------------
def expand_parameters():
    """Convert parameter definitions to all combinations"""
    # Get all global parameter variables
    params = {
        'GRID_SIZE': GRID_SIZE,
        'N_AGENTS': N_AGENTS,
        'N_OBSTACLES': N_OBSTACLES,
        'RUNS_PER_COMBINATION': RUNS_PER_COMBINATION,
        'SEED': SEED,
        'COVER_HIT_PROB': COVER_HIT_PROB,
        'MIN_HIT_PROB': MIN_HIT_PROB,
        'G_SKILL_MEAN': G_SKILL_MEAN,
        'G_SKILL_SD': G_SKILL_SD,
        'B_SKILL': B_SKILL,
        'MAX_TICKS': MAX_TICKS,
        'CHECK_DELAY_MAX': CHECK_DELAY_MAX,
        'P_ID': P_ID,
    }
    
    # Separate scanning parameters from fixed parameters
    fixed_params = {}
    scan_params = {}
    
    for name, value in params.items():
        if isinstance(value, list) and len(value) == 3:
            # This is a [from, step, to] range
            start, step, end = value
            scan_params[name] = []
            current = start
            while current <= end + 1e-10:  # Small epsilon for floating point comparison
                scan_params[name].append(round(current, 6))  # Round to avoid floating point errors
                current += step
        else:
            # This is a fixed scalar value
            fixed_params[name] = value
    
    # Generate all combinations
    if scan_params:
        param_names = list(scan_params.keys())
        param_values = list(scan_params.values())
        combinations = []
        
        for combination in product(*param_values):
            combo_dict = fixed_params.copy()
            for i, param_name in enumerate(param_names):
                combo_dict[param_name] = combination[i]
            combinations.append(combo_dict)
    else:
        # No scanning parameters, just one combination
        combinations = [fixed_params]
    
    return combinations

def run_experiment():
    """Run the full parameter scan experiment"""
    combinations = expand_parameters()
    print(f"Running {len(combinations)} parameter combinations...")
    
    # Determine if logging should be enabled (auto-disable for large runs)
    sample_params = combinations[0] if combinations else {}
    runs_per_combo = sample_params.get('RUNS_PER_COMBINATION', RUNS_PER_COMBINATION)
    logging_enabled = ENABLE_LOGGING and runs_per_combo <= 10
    
    if not logging_enabled:
        print(f"Detailed logging disabled (RUNS_PER_COMBINATION={runs_per_combo} > 10 or ENABLE_LOGGING=False)")
    
    # Create output directory
    os.makedirs('gun_results', exist_ok=True)
    
    # Create filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tsv_filename = f"gun_results/{timestamp}_guns.tsv"
    log_filename = f"gun_results/{timestamp}_guns.log" if logging_enabled else None
    
    # Collect all results
    all_results = []
    
    # Open log file for the entire experiment (if logging enabled)
    log_file = open(log_filename, 'w') if log_filename else None
    
    try:
        if log_file:
            log_file.write(f"=== EXPERIMENT LOG START ===\n")
            log_file.write(f"Timestamp: {timestamp}\n")
            log_file.write(f"Total parameter combinations: {len(combinations)}\n")
            log_file.write("="*50 + "\n\n")
        
        for i, params in enumerate(combinations):
            print(f"Running combination {i+1}/{len(combinations)}: {params}")
            if log_file:
                log_file.write(f">>> PARAMETER COMBINATION {i+1}/{len(combinations)} <<<\n")
                log_file.write(f"Parameters: {params}\n")
                log_file.write("\n")
            
            # Run multiple simulations for this parameter combination
            results = []
            base_seed = params['SEED']
            for run in range(params['RUNS_PER_COMBINATION']):
                seed = (base_seed + run) % (2**31-1)
                if log_file:
                    log_file.write(f"--- RUN {run+1}/{params['RUNS_PER_COMBINATION']} ---\n")
                result = run_once(params, seed, log_file, logging_enabled)
                results.append(result)
            
            # Calculate aggregated statistics
            if results:
                b_death_rate = sum(1 for r in results if not r['b_alive']) / len(results)
                avg_ticks = sum(r['ticks'] for r in results) / len(results)
                avg_g_dead = sum(r['g_dead'] for r in results) / len(results)
                avg_g_alive = sum(r['g_alive'] for r in results) / len(results)
            else:
                b_death_rate = avg_ticks = avg_g_dead = avg_g_alive = 0.0
            
            # Log aggregated results
            if log_file:
                log_file.write(f">>> COMBINATION {i+1} SUMMARY <<<\n")
                log_file.write(f"B death rate: {b_death_rate:.3f}\n")
                log_file.write(f"Average ticks: {avg_ticks:.2f}\n") 
                log_file.write(f"Average Gs dead: {avg_g_dead:.2f}\n")
                log_file.write(f"Average Gs alive: {avg_g_alive:.2f}\n")
                log_file.write("="*50 + "\n\n")
            
            # Combine parameters with results
            row = params.copy()
            row.update({
                'b_death_rate': b_death_rate,
                'avg_ticks': avg_ticks,
                'avg_g_dead': avg_g_dead,
                'avg_g_alive': avg_g_alive,
            })
            all_results.append(row)
    
    finally:
        if log_file:
            log_file.close()
    
    # Write results to TSV file
    if all_results:
        # Get all column names
        all_columns = set()
        for row in all_results:
            all_columns.update(row.keys())
        columns = sorted(all_columns)
        
        with open(tsv_filename, 'w') as f:
            # Write original parameter definitions as JSON comment
            original_params = {
                'GRID_SIZE': GRID_SIZE,
                'N_AGENTS': N_AGENTS,
                'N_OBSTACLES': N_OBSTACLES,
                'RUNS_PER_COMBINATION': RUNS_PER_COMBINATION,
                'SEED': SEED,
                'COVER_HIT_PROB': COVER_HIT_PROB,
                'MIN_HIT_PROB': MIN_HIT_PROB,
                'G_SKILL_MEAN': G_SKILL_MEAN,
                'G_SKILL_SD': G_SKILL_SD,
                'B_SKILL': B_SKILL,
                'MAX_TICKS': MAX_TICKS,
                'CHECK_DELAY_MAX': CHECK_DELAY_MAX,
                'P_ID': P_ID,
                'ENABLE_LOGGING': ENABLE_LOGGING,
            }
            f.write(f"# Parameter settings: {json.dumps(original_params, indent=2)}\n")
            
            # Write header
            f.write('\t'.join(columns) + '\n')
            
            # Write data rows
            for row in all_results:
                values = [str(row.get(col, '')) for col in columns]
                f.write('\t'.join(values) + '\n')
    
    print(f"Results written to {tsv_filename}")
    if log_filename:
        print(f"Detailed logs written to {log_filename}")
    print(f"Total combinations: {len(all_results)}")

if __name__ == "__main__":
    run_experiment()
