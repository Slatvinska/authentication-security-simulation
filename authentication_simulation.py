import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from math import sqrt


# ============================================================
# 1. ПАРАМЕТРИ МОДЕЛІ
# ============================================================

class Parameters:
    SIMULATIONS = 100_000
    SENSITIVITY_SIMULATIONS = 20_000
    TIME_BUDGET_SIMULATIONS = 20_000

    RANDOM_SEED = 20261205

    # Імовірність успішної компрометації пароля за одну спробу.
    PASSWORD_SUCCESS = 0.005

    # Максимальна кількість спроб в одному епізоді моделювання.
    MAX_ATTEMPTS = 100

    # Тривалість спостереження, секунд.
    TIME_HORIZON = 3600

    # Інтервал між спробами автентифікації, секунд.
    NORMAL_INTERVAL = 1
    RATE_LIMIT_INTERVAL = 60

    # Тимчасове блокування облікового запису.
    LOCKOUT_THRESHOLD = 5
    LOCKOUT_DURATION = 1800

    # Імовірність обходу MFA після компрометації пароля.
    MFA_BYPASS = 0.02

    # Абстрактна модель адаптивного виявлення.
    # Перша невдала спроба: 0.02; кожна наступна додає 0.05.
    DETECTION_BASE = 0.02
    DETECTION_INCREMENT = 0.05
    DETECTION_MAX = 0.60

    # Критичне значення для 95% довірчого інтервалу Вілсона.
    Z_VALUE = 1.96


# ============================================================
# 2. СЦЕНАРІЇ АВТЕНТИФІКАЦІЇ
# ============================================================

SCENARIOS = {
    "S0": {
        "name": "Лише пароль",
        "rate_limit": False,
        "lockout": False,
        "mfa": False,
        "detection": False
    },
    "S1": {
        "name": "Пароль + обмеження частоти",
        "rate_limit": True,
        "lockout": False,
        "mfa": False,
        "detection": False
    },
    "S2": {
        "name": "Пароль + блокування облікового запису",
        "rate_limit": False,
        "lockout": True,
        "mfa": False,
        "detection": False
    },
    "S3": {
        "name": "Пароль + багатофакторна автентифікація (MFA)",
        "rate_limit": False,
        "lockout": False,
        "mfa": True,
        "detection": False
    },
    "S4": {
        "name": "Комбінований адаптивний захист",
        "rate_limit": True,
        "lockout": True,
        "mfa": True,
        "detection": True
    },
    "S5": {
        "name": "S4 без адаптивного виявлення (контроль)",
        "rate_limit": True,
        "lockout": True,
        "mfa": True,
        "detection": False
    }
}


# ============================================================
# 3. СТАТИСТИЧНІ ФУНКЦІЇ
# ============================================================

def wilson_interval(successes, total, z=None):
    """Обчислення 95% довірчого інтервалу Вілсона."""

    if z is None:
        z = Parameters.Z_VALUE

    if total == 0:
        return np.nan, np.nan

    p = successes / total
    denominator = 1 + z**2 / total

    center = (
        p + z**2 / (2 * total)
    ) / denominator

    margin = (
        z
        * sqrt(
            p * (1 - p) / total
            + z**2 / (4 * total**2)
        )
        / denominator
    )

    return (
        max(0.0, center - margin),
        min(1.0, center + margin)
    )


def add_probability_statistics(result, name, event_array):
    """Додавання оцінки ймовірності та 95% ДІ Вілсона."""

    total = len(event_array)
    successes = int(np.sum(event_array))

    low, high = wilson_interval(successes, total)

    result[name] = successes / total
    result[name + "_ci_low"] = low
    result[name + "_ci_high"] = high


def conditional_mean(values, event_array):
    """Середній час до події лише для епізодів, у яких вона сталася."""

    selected = values[event_array]

    if len(selected) == 0:
        return np.nan

    return float(np.mean(selected))


# ============================================================
# 4. МОДЕЛЬ МОНТЕ-КАРЛО ДЛЯ АВТЕНТИФІКАЦІЇ
# ============================================================

def simulate(
    scenario,
    password_probability=None,
    simulations=None,
    seed=None,
    time_horizon=None,
    mfa_bypass=None,
    detection_base=None,
    detection_increment=None,
    detection_max=None
):
    """
    Моделювання абстрактних сценаріїв компрометації автентифікації.

    Події:
      1. Компрометація пароля.
      2. Обхід MFA, якщо MFA увімкнено.
      3. Несанкціонований доступ.
      4. Виявлення підозрілої активності.
      5. Тимчасове блокування облікового запису.

    Спроба автентифікації відбувається в момент часу elapsed.
    Виявлення фіксується в момент відповідної невдалої спроби.
    Після досягнення порога блокування воно починається одразу
    після відповідної невдалої спроби.

    Після першої компрометації пароля епізод завершується, навіть якщо MFA
    не пройдено; отже, модель дозволяє лише одне випробування MFA на епізод.
    Це сценарне припущення, а не оцінка реальної поведінки всіх систем.

    Події після горизонту не моделюються. Блокування, що перетинає горизонт,
    враховується лише до його кінця; незавершена його частина не переноситься
    на наступний епізод. Частка часу блокування ділиться на повний заданий
    горизонт спостереження й є лише непрямим індикатором доступності.
    Епізоди, що досягли ліміту спроб, завершуються в момент останньої спроби.
    """

    if scenario not in SCENARIOS:
        raise ValueError(f"Невідомий сценарій: {scenario}")

    cfg = SCENARIOS[scenario]

    n = (
        simulations
        if simulations is not None
        else Parameters.SIMULATIONS
    )

    q = (
        password_probability
        if password_probability is not None
        else Parameters.PASSWORD_SUCCESS
    )

    horizon = (
        time_horizon
        if time_horizon is not None
        else Parameters.TIME_HORIZON
    )
    mfa_bypass = Parameters.MFA_BYPASS if mfa_bypass is None else mfa_bypass
    detection_base = Parameters.DETECTION_BASE if detection_base is None else detection_base
    detection_increment = Parameters.DETECTION_INCREMENT if detection_increment is None else detection_increment
    detection_max = Parameters.DETECTION_MAX if detection_max is None else detection_max

    if not 0 < q < 1:
        raise ValueError(
            "password_probability має бути в межах (0, 1)."
        )

    if n <= 0 or horizon <= 0:
        raise ValueError(
            "Кількість симуляцій і горизонт часу мають бути додатними."
        )

    if not 0 <= mfa_bypass <= 1:
        raise ValueError("mfa_bypass має бути в межах [0, 1].")
    if not (0 <= detection_base <= 1 and 0 <= detection_increment <= 1
            and 0 <= detection_max <= 1):
        raise ValueError("Параметри виявлення мають бути в межах [0, 1].")

    rng = np.random.default_rng(seed)

    # --------------------------------------------------------
    # Змінні стану
    # --------------------------------------------------------

    active = np.ones(n, dtype=bool)

    attempts = np.zeros(n, dtype=int)
    failures = np.zeros(n, dtype=int)
    elapsed = np.zeros(n, dtype=float)
    last_attempt_time = np.full(n, np.nan)

    password_compromised = np.zeros(n, dtype=bool)
    access_granted = np.zeros(n, dtype=bool)
    detected = np.zeros(n, dtype=bool)
    locked = np.zeros(n, dtype=bool)

    # Час настання подій. NaN означає, що подія не відбулася.
    password_time = np.full(n, np.nan)
    access_time = np.full(n, np.nan)
    detection_time = np.full(n, np.nan)

    # Сукупний час перебування облікового запису в заблокованому стані.
    lockout_seconds = np.zeros(n, dtype=float)

    # Час завершення спостереження для кожного епізоду.
    end_time = np.full(n, np.nan)

    # --------------------------------------------------------
    # Цикл моделювання
    # --------------------------------------------------------

    for _ in range(Parameters.MAX_ATTEMPTS):

        idx = np.flatnonzero(active)

        if len(idx) == 0:
            break

        # Спроба не виконується, якщо горизонт спостереження
        # вже завершився. Подія рівно в момент horizon не моделюється.
        expired = elapsed[idx] >= horizon
        expired_idx = idx[expired]

        active[expired_idx] = False
        end_time[expired_idx] = horizon

        idx = idx[~expired]

        if len(idx) == 0:
            continue

        # Час поточної спроби автентифікації.
        attempt_time = elapsed[idx].copy()
        last_attempt_time[idx] = attempt_time

        attempts[idx] += 1

        success = rng.random(len(idx)) < q

        success_idx = idx[success]
        failure_idx = idx[~success]

        # ----------------------------------------------------
        # Компрометація пароля та перевірка MFA
        # ----------------------------------------------------

        if len(success_idx) > 0:

            password_compromised[success_idx] = True
            password_time[success_idx] = attempt_time[success]

            if cfg["mfa"]:
                mfa_success = (
                    rng.random(len(success_idx))
                    < mfa_bypass
                )

                access_idx = success_idx[mfa_success]

                access_granted[access_idx] = True
                access_time[access_idx] = (
                    password_time[access_idx]
                )

            else:
                access_granted[success_idx] = True
                access_time[success_idx] = (
                    password_time[success_idx]
                )

            # Після компрометації пароля епізод завершується.
            # Це стосується і випадку, коли MFA не було обійдено.
            active[success_idx] = False
            end_time[success_idx] = attempt_time[success]

        if len(failure_idx) == 0:
            continue

        # Фіксуємо невдалу спробу.
        failures[failure_idx] += 1

        # ----------------------------------------------------
        # Адаптивне виявлення аномальної активності
        # ----------------------------------------------------

        if cfg["detection"]:

            # Перша невдала спроба: BASE.
            # Друга: BASE + INCREMENT і т. д.
            p_detection = (
                detection_base
                + (failures[failure_idx] - 1)
                * detection_increment
            )

            p_detection = np.clip(
                p_detection,
                0,
                detection_max
            )

            detection_event = (
                rng.random(len(failure_idx))
                < p_detection
            )

            detected_idx = failure_idx[detection_event]

            detected[detected_idx] = True

            # Виявлення відбувається в момент невдалої спроби,
            # а не після очікування наступної спроби.
            detection_time[detected_idx] = (
                attempt_time[~success][detection_event]
            )

            active[detected_idx] = False
            end_time[detected_idx] = detection_time[detected_idx]

            # Подальша обробка лише епізодів без виявлення.
            failure_idx = failure_idx[~detection_event]

        if len(failure_idx) == 0:
            continue

        # ----------------------------------------------------
        # Тимчасове блокування облікового запису
        # ----------------------------------------------------

        lock_mask = np.zeros(len(failure_idx), dtype=bool)

        if cfg["lockout"]:
            lock_mask = (
                failures[failure_idx]
                >= Parameters.LOCKOUT_THRESHOLD
            )

        lock_idx = failure_idx[lock_mask]
        regular_idx = failure_idx[~lock_mask]

        # ----------------------------------------------------
        # Епізоди, для яких спрацювало блокування
        # ----------------------------------------------------

        if len(lock_idx) > 0:

            locked[lock_idx] = True

            # Блокування починається в момент п'ятої
            # (або порогової) невдалої спроби.
            lock_start = elapsed[lock_idx]

            remaining_time = np.maximum(
                0,
                horizon - lock_start
            )

            effective_lockout = np.minimum(
                Parameters.LOCKOUT_DURATION,
                remaining_time
            )

            lockout_seconds[lock_idx] += effective_lockout

            lock_end = (
                lock_start + Parameters.LOCKOUT_DURATION
            )

            # Після завершення блокування лічильник послідовних
            # невдалих спроб скидається.
            failures[lock_idx] = 0

            # Якщо блокування триває за межами горизонту,
            # епізод завершується на межі горизонту.
            beyond_horizon = lock_end >= horizon

            finished_idx = lock_idx[beyond_horizon]
            active[finished_idx] = False
            end_time[finished_idx] = horizon

            continuing_idx = lock_idx[~beyond_horizon]

            # Наступна спроба можлива після завершення блокування.
            elapsed[continuing_idx] = lock_end[~beyond_horizon]

        # ----------------------------------------------------
        # Епізоди без блокування: очікування до наступної спроби
        # ----------------------------------------------------

        if len(regular_idx) > 0:

            interval = (
                Parameters.RATE_LIMIT_INTERVAL
                if cfg["rate_limit"]
                else Parameters.NORMAL_INTERVAL
            )

            elapsed[regular_idx] += interval

    # --------------------------------------------------------
    # Завершення епізодів, які досягли ліміту спроб
    # --------------------------------------------------------

    remaining_idx = np.flatnonzero(active)

    if len(remaining_idx) > 0:
        # Якщо епізод завершився через ліміт спроб, часом
        # завершення вважається момент останньої фактичної спроби,
        # а не момент запланованої наступної спроби.
        end_time[remaining_idx] = np.minimum(
            last_attempt_time[remaining_idx],
            horizon
        )
        active[remaining_idx] = False

    # --------------------------------------------------------
    # Статистичні результати
    # --------------------------------------------------------

    result = {
        "scenario": scenario,
        "scenario_name": cfg["name"],
        "simulations": n,
        "password_probability_per_attempt": q,
        "time_horizon": horizon,
        "mfa_bypass": mfa_bypass,
        "detection_base": detection_base,
        "detection_increment": detection_increment,
        "detection_max": detection_max
    }

    add_probability_statistics(
        result,
        "password_compromise",
        password_compromised
    )

    add_probability_statistics(
        result,
        "unauthorized_access",
        access_granted
    )

    add_probability_statistics(
        result,
        "detection_probability",
        detected
    )

    add_probability_statistics(
        result,
        "lockout_probability",
        locked
    )

    result["mean_attempts"] = float(np.mean(attempts))
    result["mean_followup_time"] = float(np.mean(end_time))

    result["mean_time_to_password_compromise"] = conditional_mean(
        password_time,
        password_compromised
    )

    result["mean_time_to_unauthorized_access"] = conditional_mean(
        access_time,
        access_granted
    )

    result["mean_time_to_detection"] = conditional_mean(
        detection_time,
        detected
    )

    result["mean_lockout_seconds"] = float(
        np.mean(lockout_seconds)
    )

    # Інтервал Вальда для середньої частки часу блокування між епізодами.
    # Він описує лише похибку Монте-Карло, не невизначеність параметрів.
    fractions = lockout_seconds / horizon
    fraction_mean = float(np.mean(fractions))
    fraction_se = float(np.std(fractions, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    result["lockout_time_fraction"] = fraction_mean
    result["lockout_time_fraction_ci_low"] = max(0.0, fraction_mean - Parameters.Z_VALUE * fraction_se)
    result["lockout_time_fraction_ci_high"] = min(1.0, fraction_mean + Parameters.Z_VALUE * fraction_se)

    return result


# ============================================================
# 5. ОСНОВНИЙ ЕКСПЕРИМЕНТ
# ============================================================

def run_experiment():
    results = []

    for i, scenario in enumerate(SCENARIOS):
        print("Основний експеримент:", scenario)

        result = simulate(
            scenario,
            simulations=Parameters.SIMULATIONS,
            seed=Parameters.RANDOM_SEED + i
        )

        results.append(result)

    return pd.DataFrame(results)


# ============================================================
# 6. АНАЛІЗ ЧУТЛИВОСТІ
# ============================================================

def sensitivity_analysis():
    """Однофакторна чутливість до q, обходу MFA та параметрів виявлення.

    Значення є сценарними припущеннями, а не емпіричними оцінками.
    Варіювання одного параметра за раз не є повним аналізом взаємодій.
    """
    results = []
    q_values = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]

    for q_index, q in enumerate(q_values):
        for scenario_index, scenario in enumerate(SCENARIOS):
            result = simulate(
                scenario, password_probability=q,
                simulations=Parameters.SENSITIVITY_SIMULATIONS,
                seed=Parameters.RANDOM_SEED + 10_000 + q_index * 100 + scenario_index
            )
            result["sensitivity_axis"] = "password_probability"
            result["sensitivity_value"] = q
            results.append(result)

    # Чутливість до частоти обходу другого фактора: MFA-сценарії.
    for j, bypass in enumerate([0.0, 0.02, 0.10]):
        for k, scenario in enumerate(["S3", "S4", "S5"]):
            result = simulate(
                scenario, mfa_bypass=bypass,
                simulations=Parameters.SENSITIVITY_SIMULATIONS,
                seed=Parameters.RANDOM_SEED + 20_000 + j * 100 + k
            )
            result["sensitivity_axis"] = "mfa_bypass"
            result["sensitivity_value"] = bypass
            results.append(result)

    # Однофакторні перевірки кожного параметра виявлення для S4.
    for axis_index, (axis, values, kwargs) in enumerate([
        ("detection_base", [0.0, 0.02, 0.10], "detection_base"),
        ("detection_increment", [0.0, 0.025, 0.10], "detection_increment"),
        ("detection_max", [0.20, 0.60, 1.0], "detection_max"),
    ]):
        for j, value in enumerate(values):
            result = simulate(
                "S4", **{kwargs: value},
                simulations=Parameters.SENSITIVITY_SIMULATIONS,
                seed=Parameters.RANDOM_SEED + 30_000 + axis_index * 100 + j
            )
            result["sensitivity_axis"] = axis
            result["sensitivity_value"] = value
            results.append(result)

    return pd.DataFrame(results)


# ============================================================
# 7. АНАЛІЗ ЧАСОВОГО БЮДЖЕТУ
# ============================================================

def time_budget_analysis():
    """Порівняння результатів за різної тривалості спостереження."""

    time_budgets = [
        300,
        600,
        1800,
        3600
    ]

    results = []

    for budget_index, budget in enumerate(time_budgets):
        for scenario_index, scenario in enumerate(SCENARIOS):

            print(
                "Часовий бюджет:",
                scenario,
                budget,
                "с"
            )

            seed = (
                Parameters.RANDOM_SEED
                + 100_000
                + budget_index * 100
                + scenario_index
            )

            result = simulate(
                scenario,
                simulations=Parameters.TIME_BUDGET_SIMULATIONS,
                seed=seed,
                time_horizon=budget
            )

            results.append(result)

    return pd.DataFrame(results)


# ============================================================
# 8. ВІЗУАЛІЗАЦІЯ РЕЗУЛЬТАТІВ
# ============================================================

def configure_matplotlib():
    """Налаштування шрифтів для коректного відображення української мови."""

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300


def plot_results(main_results, sensitivity, time_results, output):

    configure_matplotlib()
    output.mkdir(parents=True, exist_ok=True)

    scenario_labels = [
        SCENARIOS[s]["name"]
        for s in main_results["scenario"]
    ]

    x = np.arange(len(main_results))

    # --------------------------------------------------------
    # Рисунок 1. Імовірність несанкціонованого доступу з 95% ДІ
    # --------------------------------------------------------

    values = (
        main_results["unauthorized_access"].to_numpy() * 100
    )

    lower = (
        main_results["unauthorized_access"].to_numpy()
        - main_results["unauthorized_access_ci_low"].to_numpy()
    ) * 100

    upper = (
        main_results["unauthorized_access_ci_high"].to_numpy()
        - main_results["unauthorized_access"].to_numpy()
    ) * 100

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(x, values)

    ax.errorbar(
        x,
        values,
        yerr=np.vstack([lower, upper]),
        fmt="none",
        capsize=5
    )

    ax.set_xticks(x)
    ax.set_xticklabels(scenario_labels, rotation=15, ha="right")
    ax.set_ylabel("Імовірність несанкціонованого доступу, %")
    ax.set_xlabel("Сценарій автентифікації")
    ax.set_title(
        "Імовірність несанкціонованого доступу "
        "з 95% довірчими інтервалами Вілсона"
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "01_access_probability_ci.png")
    plt.close(fig)

    # --------------------------------------------------------
    # Рисунок 2. Компрометація пароля та несанкціонований доступ
    # --------------------------------------------------------

    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        x - width / 2,
        main_results["password_compromise"] * 100,
        width,
        label="Компрометація пароля"
    )

    ax.bar(
        x + width / 2,
        main_results["unauthorized_access"] * 100,
        width,
        label="Несанкціонований доступ"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(scenario_labels, rotation=15, ha="right")
    ax.set_ylabel("Імовірність, %")
    ax.set_xlabel("Сценарій автентифікації")
    ax.set_title(
        "Порівняння ймовірності компрометації пароля "
        "та несанкціонованого доступу"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "02_compromise_vs_access.png")
    plt.close(fig)

    # --------------------------------------------------------
    # Рисунок 3. Аналіз чутливості
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    q_sensitivity = sensitivity[sensitivity["sensitivity_axis"] == "password_probability"]
    for scenario in SCENARIOS:
        part = q_sensitivity[
            q_sensitivity["scenario"] == scenario
        ].sort_values("password_probability_per_attempt")

        ax.errorbar(
            part["password_probability_per_attempt"],
            part["unauthorized_access"] * 100,
            yerr=np.vstack([
                (part["unauthorized_access"] - part["unauthorized_access_ci_low"]) * 100,
                (part["unauthorized_access_ci_high"] - part["unauthorized_access"]) * 100,
            ]),
            marker="o", capsize=3,
            label=f"{scenario} — {SCENARIOS[scenario]['name']}"
        )

    ax.set_xlabel(
        "Імовірність успішної компрометації пароля за одну спробу"
    )
    ax.set_ylabel("Імовірність несанкціонованого доступу, %")
    ax.set_title(
        "Аналіз чутливості результатів до ймовірності "
        "компрометації пароля"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "03_sensitivity_analysis.png")
    plt.close(fig)

    # Окремі графіки чутливості до MFA та кожного параметра виявлення.
    subset = sensitivity[sensitivity["sensitivity_axis"] == "mfa_bypass"]
    fig, ax = plt.subplots(figsize=(10, 6))
    for scenario in ["S3", "S4", "S5"]:
        part = subset[subset["scenario"] == scenario].sort_values("sensitivity_value")
        ax.errorbar(
            part["sensitivity_value"], part["unauthorized_access"] * 100,
            yerr=np.vstack([
                (part["unauthorized_access"] - part["unauthorized_access_ci_low"]) * 100,
                (part["unauthorized_access_ci_high"] - part["unauthorized_access"]) * 100,
            ]), marker="o", capsize=4,
            label=f"{scenario} — {SCENARIOS[scenario]['name']}"
        )
    ax.set_xlabel("Імовірність обходу MFA")
    ax.set_ylabel("Імовірність несанкціонованого доступу, %")
    ax.set_title("Чутливість ризику доступу до ймовірності обходу MFA")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "07_mfa_sensitivity.png")
    plt.close(fig)

    detection_axes = ["detection_base", "detection_increment", "detection_max"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    detection_labels = {
        "detection_base": ("Базова імовірність", [0.0, 0.02, 0.10]),
        "detection_increment": ("Приріст імовірності", [0.0, 0.025, 0.10]),
        "detection_max": ("Гранична імовірність", [0.20, 0.60, 1.0]),
    }
    for ax, axis in zip(axes, detection_axes):
        part = sensitivity[sensitivity["sensitivity_axis"] == axis].sort_values("sensitivity_value")
        ax.errorbar(
            part["sensitivity_value"], part["unauthorized_access"] * 100,
            yerr=np.vstack([
                (part["unauthorized_access"] - part["unauthorized_access_ci_low"]) * 100,
                (part["unauthorized_access_ci_high"] - part["unauthorized_access"]) * 100,
            ]), marker="o", capsize=4, color="#286090"
        )
        ax.set_xlabel(detection_labels[axis][0])
        ax.set_xticks(detection_labels[axis][1])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Несанкціонований доступ, %")
    fig.suptitle("Однофакторна чутливість S4 до параметрів адаптивного виявлення")
    fig.tight_layout()
    fig.savefig(output / "08_detection_sensitivity.png")
    plt.close(fig)

    # --------------------------------------------------------
    # Рисунок 4. Аналіз часового бюджету
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    for scenario in SCENARIOS:
        part = time_results[
            time_results["scenario"] == scenario
        ].sort_values("time_horizon")

        ax.errorbar(
            part["time_horizon"] / 60,
            part["unauthorized_access"] * 100,
            yerr=np.vstack([
                (part["unauthorized_access"] - part["unauthorized_access_ci_low"]) * 100,
                (part["unauthorized_access_ci_high"] - part["unauthorized_access"]) * 100,
            ]),
            marker="o", capsize=3,
            label=f"{scenario} — {SCENARIOS[scenario]['name']}"
        )

    ax.set_xlabel("Тривалість спостереження, хв")
    ax.set_ylabel("Імовірність несанкціонованого доступу, %")
    ax.set_title(
        "Залежність імовірності несанкціонованого доступу "
        "від тривалості спостереження"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "04_time_budget_analysis.png")
    plt.close(fig)

    # --------------------------------------------------------
    # Рисунок 5. Імовірність блокування облікового запису
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        x,
        main_results["lockout_probability"] * 100
    )

    ax.set_xticks(x)
    ax.set_xticklabels(scenario_labels, rotation=15, ha="right")
    ax.set_ylabel("Імовірність блокування, %")
    ax.set_xlabel("Сценарій автентифікації")
    ax.set_title(
        "Імовірність хоча б одного тимчасового блокування "
        "облікового запису"
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "05_lockout_probability.png")
    plt.close(fig)

    # --------------------------------------------------------
    # Рисунок 6. Частка часу перебування в заблокованому стані
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    lockout_mean = main_results["lockout_time_fraction"].to_numpy() * 100
    lockout_low = main_results["lockout_time_fraction_ci_low"].to_numpy() * 100
    lockout_high = main_results["lockout_time_fraction_ci_high"].to_numpy() * 100
    ax.bar(x, lockout_mean)
    ax.errorbar(
        x, lockout_mean,
        yerr=np.vstack([lockout_mean - lockout_low, lockout_high - lockout_mean]),
        fmt="none", capsize=5, color="black"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(scenario_labels, rotation=15, ha="right")
    ax.set_ylabel("Частка часу блокування, %")
    ax.set_xlabel("Сценарій автентифікації")
    ax.set_title(
        "Частка часу блокування з 95% ДІ Монте-Карло "
        "(непрямий показник доступності)"
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "06_lockout_time_fraction.png")
    plt.close(fig)


# ============================================================
# 9. ЕКСПОРТ РЕЗУЛЬТАТІВ
# ============================================================

def export_results(main_results, sensitivity, time_results, output):

    output.mkdir(parents=True, exist_ok=True)

    main_results.to_csv(
        output / "main_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    sensitivity.to_csv(
        output / "sensitivity_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    time_results.to_csv(
        output / "time_budget_results.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 10. ОСНОВНА ПРОГРАМА
# ============================================================

def main():

    print("=" * 70)
    print("ІМІТАЦІЙНА МОДЕЛЬ БЕЗПЕКИ МЕХАНІЗМІВ АВТЕНТИФІКАЦІЇ")
    print("=" * 70)

    output = Path("auth_simulation_results")
    output.mkdir(parents=True, exist_ok=True)

    # Основний експеримент.
    main_results = run_experiment()

    # Аналіз чутливості.
    sensitivity = sensitivity_analysis()

    # Аналіз часового бюджету.
    time_results = time_budget_analysis()

    # Експорт таблиць.
    export_results(
        main_results,
        sensitivity,
        time_results,
        output
    )

    # Побудова рисунків.
    plot_results(
        main_results,
        sensitivity,
        time_results,
        output
    )

    # --------------------------------------------------------
    # Виведення основних результатів
    # --------------------------------------------------------

    display_columns = [
        "scenario",
        "password_compromise",
        "password_compromise_ci_low",
        "password_compromise_ci_high",
        "unauthorized_access",
        "unauthorized_access_ci_low",
        "unauthorized_access_ci_high",
        "detection_probability",
        "lockout_probability",
        "mean_attempts",
        "mean_followup_time",
        "mean_time_to_password_compromise",
        "mean_time_to_unauthorized_access",
        "lockout_time_fraction",
        "lockout_time_fraction_ci_low",
        "lockout_time_fraction_ci_high"
    ]

    print("\nАналітична перевірка S0 за незалежних спроб:")
    analytic_s0 = 1 - (1 - Parameters.PASSWORD_SUCCESS) ** Parameters.MAX_ATTEMPTS
    print(f"P(компрометація за {Parameters.MAX_ATTEMPTS} спроб) = {analytic_s0:.6%}; "
          f"симуляція S0 = {main_results.loc[main_results.scenario == 'S0', 'password_compromise'].iloc[0]:.6%}")

    print("\nРЕЗУЛЬТАТИ ОСНОВНОГО ЕКСПЕРИМЕНТУ")

    print(
        main_results[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}"
        )
    )

    print("\nРЕЗУЛЬТАТИ АНАЛІЗУ ЧАСОВОГО БЮДЖЕТУ")

    print(
        time_results[
            [
                "scenario",
                "time_horizon",
                "password_compromise",
                "unauthorized_access",
                "detection_probability",
                "lockout_probability"
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}"
        )
    )

    print("\nФайли збережено в каталозі:")
    print(output.resolve())

    print("\nМоделювання завершено.")


if __name__ == "__main__":
    main()
