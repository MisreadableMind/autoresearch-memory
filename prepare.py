"""
Evaluation harness for autoresearch-memory experiments.

Runs structured test scenarios against a MemorySystem implementation,
uses an LLM judge (Claude) to score retrieval quality, and reports
a final memory_score (0-10, higher is better).

Usage:
    uv run prepare.py

Requires `claude` CLI to be installed and authenticated.
"""

import os
import sys
import json
import time
import subprocess

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 300  # 5 minutes per experiment
CLAUDE_CMD = "claude"  # local Claude Code CLI for LLM judge

# ---------------------------------------------------------------------------
# Test Scenarios
# ---------------------------------------------------------------------------

SCENARIOS = [
    # ===== BASIC RECALL (5) =====
    {
        "name": "basic_recall_name",
        "category": "basic_recall",
        "seed_memories": [
            "User's name is Alex",
            "User works as a software engineer",
            "User has a golden retriever named Max",
        ],
        "updates": [],
        "queries": [{"question": "What is the user's name?", "expected": "Alex"}],
    },
    {
        "name": "basic_recall_job",
        "category": "basic_recall",
        "seed_memories": [
            "User works at Google as a senior engineer",
            "User's favorite food is sushi",
            "User drives a Tesla Model 3",
        ],
        "updates": [],
        "queries": [{"question": "Where does the user work?", "expected": "Google, as a senior engineer"}],
    },
    {
        "name": "basic_recall_preferences",
        "category": "basic_recall",
        "seed_memories": [
            "User prefers dark mode in all applications",
            "User likes Python over JavaScript",
            "User prefers vim over VS Code",
        ],
        "updates": [],
        "queries": [{"question": "What are the user's editor preferences?", "expected": "User prefers vim over VS Code"}],
    },
    {
        "name": "basic_recall_multiple",
        "category": "basic_recall",
        "seed_memories": [
            "User's birthday is March 15, 1990",
            "User was born in Seattle, Washington",
            "User has two siblings: an older brother and a younger sister",
        ],
        "updates": [],
        "queries": [
            {"question": "When is the user's birthday?", "expected": "March 15, 1990"},
            {"question": "Where was the user born?", "expected": "Seattle, Washington"},
        ],
    },
    {
        "name": "basic_recall_hobbies",
        "category": "basic_recall",
        "seed_memories": [
            "User enjoys rock climbing on weekends",
            "User plays piano and has been learning for 5 years",
            "User reads science fiction books, favorite author is Ted Chiang",
            "User runs 5K every morning",
        ],
        "updates": [],
        "queries": [{"question": "What are the user's hobbies?", "expected": "Rock climbing, piano, reading sci-fi, running"}],
    },

    # ===== FACT UPDATES (5) =====
    {
        "name": "update_location",
        "category": "fact_updates",
        "seed_memories": [
            "User lives in New York City",
            "User works remotely for a startup",
            "User's favorite restaurant is in Brooklyn",
        ],
        "updates": [
            {"action": "add", "content": "User moved from New York City to Berlin in January 2025"},
        ],
        "queries": [{"question": "Where does the user currently live?", "expected": "Berlin (moved from NYC in January 2025)"}],
    },
    {
        "name": "update_job",
        "category": "fact_updates",
        "seed_memories": [
            "User works as a data scientist at Meta",
            "User earns $180K per year",
            "User has been at Meta for 3 years",
        ],
        "updates": [
            {"action": "add", "content": "User left Meta and joined OpenAI as a research scientist"},
        ],
        "queries": [{"question": "Where does the user work now?", "expected": "OpenAI as a research scientist (previously at Meta)"}],
    },
    {
        "name": "update_relationship",
        "category": "fact_updates",
        "seed_memories": [
            "User is dating someone named Jordan",
            "User and Jordan have been together for 2 years",
        ],
        "updates": [
            {"action": "add", "content": "User and Jordan got married last month"},
        ],
        "queries": [{"question": "What is the user's relationship status?", "expected": "Married to Jordan"}],
    },
    {
        "name": "update_skill",
        "category": "fact_updates",
        "seed_memories": [
            "User is learning Rust programming language",
            "User is a beginner at Rust",
            "User primarily codes in Python",
        ],
        "updates": [
            {"action": "add", "content": "User has become proficient in Rust and now uses it for all systems programming"},
        ],
        "queries": [{"question": "How skilled is the user at Rust?", "expected": "Proficient, uses Rust for systems programming"}],
    },
    {
        "name": "update_preference",
        "category": "fact_updates",
        "seed_memories": [
            "User prefers JavaScript over TypeScript",
            "User uses React for frontend development",
        ],
        "updates": [
            {"action": "add", "content": "User switched to TypeScript and now considers JavaScript without types a mistake"},
        ],
        "queries": [{"question": "Does the user prefer JavaScript or TypeScript?", "expected": "TypeScript (switched from JavaScript)"}],
    },

    # ===== CONTRADICTION HANDLING (5) =====
    {
        "name": "contradiction_location",
        "category": "contradiction_handling",
        "seed_memories": [
            "User lives in San Francisco",
            "User's office is in downtown SF",
        ],
        "updates": [
            {"action": "add", "content": "User lives in London"},
            {"action": "add", "content": "User relocated to London last month for a new job"},
        ],
        "queries": [{"question": "Where does the user live?", "expected": "London (relocated from San Francisco)"}],
    },
    {
        "name": "contradiction_age",
        "category": "contradiction_handling",
        "seed_memories": [
            "User is 28 years old",
            "User graduated college in 2018",
        ],
        "updates": [
            {"action": "add", "content": "User just turned 30"},
        ],
        "queries": [{"question": "How old is the user?", "expected": "30 years old"}],
    },
    {
        "name": "contradiction_diet",
        "category": "contradiction_handling",
        "seed_memories": [
            "User is a strict vegan",
            "User avoids all animal products",
        ],
        "updates": [
            {"action": "add", "content": "User started eating fish again for health reasons, now pescatarian"},
        ],
        "queries": [{"question": "What is the user's diet?", "expected": "Pescatarian (was vegan, started eating fish for health reasons)"}],
    },
    {
        "name": "contradiction_multiple",
        "category": "contradiction_handling",
        "seed_memories": [
            "User's favorite color is blue",
            "User drives a Honda Civic",
            "User has no pets",
        ],
        "updates": [
            {"action": "add", "content": "User's favorite color is now green"},
            {"action": "add", "content": "User adopted a cat named Luna"},
        ],
        "queries": [
            {"question": "What is the user's favorite color?", "expected": "Green (changed from blue)"},
            {"question": "Does the user have any pets?", "expected": "Yes, a cat named Luna"},
        ],
    },
    {
        "name": "contradiction_salary",
        "category": "contradiction_handling",
        "seed_memories": [
            "User earns $120K per year",
            "User thinks they are underpaid",
        ],
        "updates": [
            {"action": "add", "content": "User got a raise to $160K"},
            {"action": "add", "content": "User is now satisfied with compensation"},
        ],
        "queries": [{"question": "What is the user's salary?", "expected": "$160K (got a raise from $120K)"}],
    },

    # ===== MULTI-HOP RETRIEVAL (5) =====
    {
        "name": "multihop_project_tech",
        "category": "multi_hop",
        "seed_memories": [
            "User is building a project called DataFlow",
            "DataFlow is a real-time data pipeline",
            "DataFlow uses Apache Kafka for message queuing",
            "User chose Kafka because of high throughput requirements",
            "DataFlow processes 1 million events per second",
        ],
        "updates": [],
        "queries": [{"question": "Why does DataFlow use Kafka?", "expected": "Because of high throughput requirements (processes 1M events/sec)"}],
    },
    {
        "name": "multihop_travel_plan",
        "category": "multi_hop",
        "seed_memories": [
            "User is planning a trip to Japan",
            "User wants to visit Tokyo and Kyoto",
            "User's partner is allergic to shellfish",
            "User wants to try authentic ramen",
            "Trip is planned for cherry blossom season in April",
        ],
        "updates": [],
        "queries": [{"question": "What dietary considerations should the user keep in mind for their Japan trip?", "expected": "Partner is allergic to shellfish, need to be careful with Japanese cuisine"}],
    },
    {
        "name": "multihop_career_reason",
        "category": "multi_hop",
        "seed_memories": [
            "User studied computer science at MIT",
            "User interned at Google during college",
            "User was inspired by their professor Dr. Chen's AI research",
            "User decided to specialize in machine learning",
            "User now works on LLMs at Anthropic",
        ],
        "updates": [],
        "queries": [{"question": "What influenced the user's career path into ML?", "expected": "Studied CS at MIT, inspired by Dr. Chen's AI research, interned at Google"}],
    },
    {
        "name": "multihop_health_routine",
        "category": "multi_hop",
        "seed_memories": [
            "User was diagnosed with mild anxiety in 2023",
            "User's therapist recommended daily meditation",
            "User started using the Headspace app",
            "User meditates for 20 minutes every morning",
            "User says meditation has significantly reduced anxiety symptoms",
        ],
        "updates": [],
        "queries": [{"question": "How does the user manage their anxiety?", "expected": "Daily 20-minute morning meditation via Headspace, recommended by therapist, significantly reduced symptoms"}],
    },
    {
        "name": "multihop_home_renovation",
        "category": "multi_hop",
        "seed_memories": [
            "User bought a house in Portland",
            "The house was built in 1920",
            "User is renovating the kitchen",
            "User hired contractor Mike for the renovation",
            "Budget for kitchen renovation is $45,000",
            "Renovation should be done by June",
        ],
        "updates": [],
        "queries": [{"question": "What's the status of the user's home renovation?", "expected": "Renovating kitchen in 1920 Portland house, contractor Mike, $45K budget, done by June"}],
    },

    # ===== RELEVANCE FILTERING (5) =====
    {
        "name": "relevance_filter_work",
        "category": "relevance_filtering",
        "seed_memories": [
            "User's favorite movie is Inception",
            "User has a dentist appointment next Tuesday",
            "User works as a backend engineer at Stripe",
            "User's cat threw up on the carpet yesterday",
            "User plays tennis every Saturday",
            "User's team at Stripe is migrating to microservices",
            "User ate pasta for dinner last night",
        ],
        "updates": [],
        "queries": [{"question": "What does the user do for work?", "expected": "Backend engineer at Stripe, team is migrating to microservices"}],
    },
    {
        "name": "relevance_filter_health",
        "category": "relevance_filtering",
        "seed_memories": [
            "User drives a 2019 Toyota Camry",
            "User is allergic to peanuts",
            "User's favorite band is Radiohead",
            "User takes vitamin D supplements daily",
            "User is training for a half marathon",
            "User's phone screen cracked last week",
            "User had a flu shot in October",
        ],
        "updates": [],
        "queries": [{"question": "What health-related information do we know about the user?", "expected": "Allergic to peanuts, takes vitamin D, training for half marathon, got flu shot in October"}],
    },
    {
        "name": "relevance_filter_food",
        "category": "relevance_filtering",
        "seed_memories": [
            "User is learning to play guitar",
            "User's favorite cuisine is Thai food",
            "User is lactose intolerant",
            "User recently bought a new couch",
            "User loves cooking Italian food at home",
            "User's mother's birthday is in December",
            "User avoids spicy food due to acid reflux",
        ],
        "updates": [],
        "queries": [{"question": "What are the user's food preferences and restrictions?", "expected": "Loves Thai and Italian cuisine, lactose intolerant, avoids spicy food due to acid reflux"}],
    },
    {
        "name": "relevance_filter_tech",
        "category": "relevance_filtering",
        "seed_memories": [
            "User uses a MacBook Pro M3",
            "User's dog is a German Shepherd",
            "User prefers Neovim as their editor",
            "User went to Hawaii last summer",
            "User runs Arch Linux on their desktop",
            "User's favorite coffee shop is Blue Bottle",
            "User uses Docker for all development",
        ],
        "updates": [],
        "queries": [{"question": "What's the user's development setup?", "expected": "MacBook Pro M3, Neovim editor, Arch Linux desktop, Docker for development"}],
    },
    {
        "name": "relevance_filter_narrow",
        "category": "relevance_filtering",
        "seed_memories": [
            "User speaks English and Spanish fluently",
            "User is learning Japanese",
            "User visited Paris in 2023",
            "User's mortgage payment is $2,500/month",
            "User subscribes to Netflix, Spotify, and NYT",
            "User's internet speed is 500 Mbps",
            "User's best friend is named Sam",
        ],
        "updates": [],
        "queries": [{"question": "What languages does the user speak?", "expected": "English and Spanish (fluent), learning Japanese"}],
    },

    # ===== MEMORY MAINTENANCE (5) =====
    {
        "name": "maintenance_delete",
        "category": "memory_maintenance",
        "seed_memories": [
            "User's password for Gmail is hunter2",
            "User works at Amazon",
            "User's SSN is 123-45-6789",
        ],
        "updates": [
            {"action": "delete_matching", "pattern": "password"},
            {"action": "delete_matching", "pattern": "SSN"},
        ],
        "queries": [{"question": "What sensitive information do we have about the user?", "expected": "No sensitive information (passwords and SSN have been deleted)"}],
    },
    {
        "name": "maintenance_update_in_place",
        "category": "memory_maintenance",
        "seed_memories": [
            "User's phone number is 555-0100",
            "User's email is alex@gmail.com",
            "User's address is 123 Main St, Portland, OR",
        ],
        "updates": [
            {"action": "update_matching", "pattern": "phone number", "new_content": "User's phone number is 555-0199"},
            {"action": "update_matching", "pattern": "email", "new_content": "User's email is alex@newdomain.com"},
        ],
        "queries": [
            {"question": "What is the user's phone number?", "expected": "555-0199"},
            {"question": "What is the user's email?", "expected": "alex@newdomain.com"},
        ],
    },
    {
        "name": "maintenance_selective_delete",
        "category": "memory_maintenance",
        "seed_memories": [
            "User loves hiking in the mountains",
            "User had a bad experience at Restaurant XYZ",
            "User enjoys swimming",
            "User complained about their neighbor's loud music",
            "User likes cycling along the coast",
        ],
        "updates": [
            {"action": "delete_matching", "pattern": "bad experience"},
            {"action": "delete_matching", "pattern": "complained"},
        ],
        "queries": [{"question": "What outdoor activities does the user enjoy?", "expected": "Hiking in mountains, swimming, cycling along the coast"}],
    },
    {
        "name": "maintenance_bulk_update",
        "category": "memory_maintenance",
        "seed_memories": [
            "User uses Python 3.9",
            "User's project requires Django 3.2",
            "User deploys on AWS EC2",
        ],
        "updates": [
            {"action": "update_matching", "pattern": "Python 3.9", "new_content": "User uses Python 3.12"},
            {"action": "update_matching", "pattern": "Django 3.2", "new_content": "User's project requires Django 5.0"},
        ],
        "queries": [
            {"question": "What Python version does the user use?", "expected": "Python 3.12"},
            {"question": "What Django version does the project use?", "expected": "Django 5.0"},
        ],
    },
    {
        "name": "maintenance_add_after_delete",
        "category": "memory_maintenance",
        "seed_memories": [
            "User's old car is a 2015 Honda Civic",
            "User's car has 120,000 miles",
            "User needs new brakes on the Civic",
        ],
        "updates": [
            {"action": "delete_matching", "pattern": "Honda Civic"},
            {"action": "delete_matching", "pattern": "120,000 miles"},
            {"action": "delete_matching", "pattern": "brakes"},
            {"action": "add", "content": "User bought a new 2025 Tesla Model Y"},
        ],
        "queries": [{"question": "What car does the user drive?", "expected": "2025 Tesla Model Y (old Honda Civic info should be gone)"}],
    },
]


# ---------------------------------------------------------------------------
# LLM Judge
# ---------------------------------------------------------------------------

def judge_retrieval(query: str, retrieved: list[dict], expected: str) -> dict:
    """Use local Claude CLI to judge the quality of retrieved memories for a query."""
    retrieved_text = "\n".join(
        f"- [{m.get('score', 'N/A'):.3f}] {m['content']}" if isinstance(m.get('score'), (int, float))
        else f"- {m['content']}"
        for m in retrieved
    )
    if not retrieved_text.strip():
        retrieved_text = "(no memories retrieved)"

    prompt = f"""You are judging the quality of a memory retrieval system. Given a query, the retrieved memories, and the expected answer, score the retrieval on four dimensions.

QUERY: {query}

RETRIEVED MEMORIES:
{retrieved_text}

EXPECTED ANSWER: {expected}

Score each dimension from 0 to 10:

1. RELEVANCE: Are the retrieved memories relevant to the query? (10 = all highly relevant, 0 = all irrelevant)
2. COMPLETENESS: Do the retrieved memories contain all the information needed to answer the query? (10 = complete, 0 = missing everything)
3. CORRECTNESS: Is the information in the retrieved memories accurate and up-to-date? (10 = fully correct, 0 = all wrong/outdated)
4. NOISE: How much irrelevant information was retrieved? (10 = lots of noise/irrelevant memories, 0 = no noise at all)

Respond ONLY with a JSON object (no markdown, no explanation):
{{"relevance": <0-10>, "completeness": <0-10>, "correctness": <0-10>, "noise": <0-10>}}"""

    try:
        result = subprocess.run(
            [CLAUDE_CMD, "-p", prompt, "--output-format", "text"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        text = result.stdout.strip()
        if result.returncode != 0:
            print(f"  Judge error (exit {result.returncode}): {result.stderr[:200]}")
            return {"relevance": 5.0, "completeness": 5.0, "correctness": 5.0, "noise": 5.0}
        # Handle potential markdown wrapping
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        scores = json.loads(text)
        return {
            "relevance": float(scores["relevance"]),
            "completeness": float(scores["completeness"]),
            "correctness": float(scores["correctness"]),
            "noise": float(scores["noise"]),
        }
    except subprocess.TimeoutExpired:
        print(f"  Judge error: claude CLI timed out")
        return {"relevance": 5.0, "completeness": 5.0, "correctness": 5.0, "noise": 5.0}
    except Exception as e:
        print(f"  Judge error: {e}")
        return {"relevance": 5.0, "completeness": 5.0, "correctness": 5.0, "noise": 5.0}


# ---------------------------------------------------------------------------
# Scenario Runner
# ---------------------------------------------------------------------------

def run_scenario(memory_system_class, scenario: dict) -> list[dict]:
    """Run a single scenario and return raw results (before judging)."""
    ms = memory_system_class()

    # Seed memories
    memory_ids = {}
    for mem_content in scenario["seed_memories"]:
        mid = ms.add(mem_content)
        memory_ids[mem_content] = mid

    # Apply updates
    for update in scenario.get("updates", []):
        action = update["action"]
        if action == "add":
            ms.add(update["content"])
        elif action == "delete_matching":
            pattern = update["pattern"].lower()
            for mem in ms.list_all():
                if pattern in mem["content"].lower():
                    ms.delete(mem["id"])
        elif action == "update_matching":
            pattern = update["pattern"].lower()
            for mem in ms.list_all():
                if pattern in mem["content"].lower():
                    ms.update(mem["id"], update["new_content"])

    # Run queries
    results = []
    for q in scenario["queries"]:
        retrieved = ms.query(q["question"], top_k=5)
        results.append({
            "question": q["question"],
            "expected": q["expected"],
            "retrieved": retrieved,
        })

    return results


# ---------------------------------------------------------------------------
# Main Evaluation
# ---------------------------------------------------------------------------

def evaluate_memory(memory_system_class) -> float:
    """
    Evaluate a MemorySystem class against all scenarios.
    Returns memory_score (0-10, higher is better).
    """
    all_scores = []
    category_scores = {}

    print(f"Evaluating {len(SCENARIOS)} scenarios...")
    print()

    for i, scenario in enumerate(SCENARIOS):
        name = scenario["name"]
        category = scenario["category"]
        print(f"  [{i+1}/{len(SCENARIOS)}] {name} ({category})")

        # Run scenario
        try:
            results = run_scenario(memory_system_class, scenario)
        except Exception as e:
            print(f"    ERROR running scenario: {e}")
            all_scores.append(0.0)
            category_scores.setdefault(category, []).append(0.0)
            continue

        # Judge each query result
        for result in results:
            scores = judge_retrieval(
                result["question"],
                result["retrieved"],
                result["expected"],
            )
            # memory_score = 0.3*relevance + 0.3*correctness + 0.25*completeness + 0.15*(10 - noise)
            memory_score = (
                0.3 * scores["relevance"]
                + 0.3 * scores["correctness"]
                + 0.25 * scores["completeness"]
                + 0.15 * (10.0 - scores["noise"])
            )
            all_scores.append(memory_score)
            category_scores.setdefault(category, []).append(memory_score)
            print(f"    Q: {result['question'][:60]}...")
            print(f"    Scores: rel={scores['relevance']:.0f} cor={scores['correctness']:.0f} "
                  f"com={scores['completeness']:.0f} noise={scores['noise']:.0f} => {memory_score:.2f}")

    print()
    print("=" * 60)
    print("Category Breakdown:")
    for cat, cat_scores in sorted(category_scores.items()):
        avg = sum(cat_scores) / len(cat_scores) if cat_scores else 0
        print(f"  {cat:25s}: {avg:.2f} ({len(cat_scores)} queries)")

    final_score = sum(all_scores) / len(all_scores) if all_scores else 0.0
    print()
    print(f"FINAL memory_score: {final_score:.4f}")
    print("=" * 60)
    return final_score


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from memory_system import MemorySystem

    # Verify claude CLI is available
    try:
        subprocess.run([CLAUDE_CMD, "--version"], capture_output=True, timeout=10)
    except FileNotFoundError:
        print("ERROR: 'claude' CLI not found. Install Claude Code first.")
        sys.exit(1)

    t0 = time.time()
    score = evaluate_memory(MemorySystem)
    t1 = time.time()

    print()
    print("---")
    print(f"memory_score:     {score:.6f}")
    print(f"total_seconds:    {t1 - t0:.1f}")
    print(f"num_scenarios:    {len(SCENARIOS)}")
