# Grid Gunfight Simulator

A grid-based agent simulation designed to analyze the dynamics of armed civilian response in crisis scenarios. 
This project uses computational modeling to examine the claim that 
"the only way to stop a bad guy with a gun is a good guy with a gun" through 
realistic tactical simulation.

## Overview

The simulator models a tactical scenario where one "bad actor" (B) 
initiates violence from a defensive corner position, while multiple "good actors" (Gs) 
must identify the threat and potentially respond with force. The simulation incorporates realistic 
human factors including skill variation, reaction delays, misidentification under stress, and tactical considerations like cover and distance.

## Features

- **Individual Agent Skills**: Each agent has unique marksmanship abilities modeled as distance-accuracy falloff rates
- **Realistic Human Factors**: Reaction delays, misidentification probability, and stress-induced decision making
- **Tactical Environment**: Grid-based world with obstacles, cover mechanics, and line-of-sight calculations
- **Parameter Scanning**: Automated experimentation across multiple parameter combinations
- **Comprehensive Logging**: Detailed event logs for debugging and analysis (auto-disabled for large runs)
- **Data Export**: Results exported to timestamped TSV files with parameter metadata

## Core Mechanics

### Agent Behavior
- **Bad Actor (B)**: Starts in fortified corner position, shoots at nearest targets
- **Good Actors (Gs)**: Must identify shooter among other agents, seek cover, and return fire if convinced of threat

### Skill System
- **B_SKILL**: Fixed skill level for the bad actor (typically very high)
- **G_SKILL_MEAN/G_SKILL_SD**: Normal distribution parameters for good actor skills
- Higher skill values = worse accuracy (represents accuracy falloff per distance unit)

### Identification System
- **P_ID**: Probability of correctly identifying an agent's role (G vs B)
- **CHECK_DELAY_MAX**: Maximum random delay before agents start checking for threats
- Agents check one potential shooter per tick, starting with nearest

### Combat System
- Distance-based accuracy degradation using individual skill levels
- Cover reduces hit probability to COVER_HIT_PROB when line-of-sight is blocked
- Simultaneous shot resolution each tick

There are no external dependencies required - uses only Python3 standard library.

## Configuration

Edit parameters at the top of `guns.py`:

### Parameter Types
- **Scalar values**: Fixed for all runs (e.g., `GRID_SIZE = 10`)
- **Range values**: Scanned automatically (e.g., `P_ID = [0.5, 0.1, 1.0]` scans from 0.5 to 1.0 by 0.1)

### Key Parameters
```python
# World setup
GRID_SIZE = 10                    # Grid dimensions
N_AGENTS = 10                     # Total agents including B
N_OBSTACLES = 12                  # Obstacle count
RUNS_PER_COMBINATION = 100        # Simulations per parameter set

# Skills (individual DIST_SLOPE values)
G_SKILL_MEAN = 0.05              # Average G accuracy falloff
G_SKILL_SD = 0.02                # G skill variation
B_SKILL = 0.01                   # B accuracy falloff (lower = better)

# Identification
P_ID = [0.5, 0.1, 1.0]           # Identification accuracy (range)
CHECK_DELAY_MAX = 3              # Max reaction delay ticks

# Combat
COVER_HIT_PROB = [0.1, 0.1, 0.5] # Hit chance when in cover (range)
MIN_HIT_PROB = 0.05              # Minimum hit probability floor

# Logging
ENABLE_LOGGING = True            # Auto-disabled when RUNS_PER_COMBINATION > 10
```

## Output

### TSV Results
Results saved to `gun_results/YYYYMMDD_HHMMSS_guns.tsv`:
- Parameter combinations with aggregated statistics
- Columns: all parameters + b_death_rate, avg_ticks, avg_g_dead, avg_g_alive
- JSON parameter metadata in header

### Detailed Logs
When enabled (and nruns < 10), `gun_results/YYYYMMDD_HHMMSS_guns.log` contains:
- Agent creation with positions and skill levels
- Movement and cover-seeking behavior
- Identification attempts and results
- Shot-by-shot combat with hit probabilities
- Simulation outcomes

## Example Usage

### Quick Test Run
```python
# Set small run count for detailed logging
RUNS_PER_COMBINATION = 5
P_ID = 0.8  # Fixed identification accuracy
```

### Parameter Sweep
```python
# Large-scale experiment
RUNS_PER_COMBINATION = 200
P_ID = [0.4, 0.1, 1.0]           # Test 7 identification levels
G_SKILL_MEAN = [0.02, 0.01, 0.08] # Test 7 skill levels
# Results in 49 parameter combinations
```

### Specific Scenarios
```python
# Highly trained bad actor vs civilians
B_SKILL = 0.005
G_SKILL_MEAN = 0.08
G_SKILL_SD = 0.03

# Professional vs professional
B_SKILL = 0.01
G_SKILL_MEAN = 0.015
G_SKILL_SD = 0.005
```

## Research Applications

This simulator is designed to explore questions such as:

- How does skill variation among defenders affect outcomes?
- What role does rapid threat identification play in crisis response?
- How do environmental factors (cover, positioning) influence survival rates?
- Under what conditions does armed civilian response improve vs worsen outcomes?

## Technical Notes

- Uses Bresenham's line algorithm for line-of-sight calculations
- Breadth-first search for cover pathfinding
- Gaussian distribution for realistic skill variation
- Manhattan distance for movement and accuracy calculations
- Simultaneous action resolution prevents timing artifacts

## Development

The codebase was developed through collaborative AI assistance, leveraging both Claude and ChatGPT to refine agent behaviors, optimize algorithms, and identify edge cases in complex tactical scenarios.

## License

MIT Open Source License: (https://opensource.org/license/mit)

## Disclaimer

This simulation is intended for research and educational purposes only. 
Results should be interpreted carefully and not used as the sole basis for policy decisions. 
The model makes simplifying assumptions about complex human behavior and real-world tactical situations.
