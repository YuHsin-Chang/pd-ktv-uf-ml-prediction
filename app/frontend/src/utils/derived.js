// Same formulas used by the backend; we duplicate for instant sidebar preview.
export function bmi(heightCm, weightKg) {
  if (!heightCm || !weightKg) return 0;
  const m = heightCm / 100;
  return weightKg / (m * m);
}

// BSA: Mosteller (consistent with the training data and backend features.bsa_mosteller)
export function bsa(heightCm, weightKg) {
  if (!heightCm || !weightKg) return 0;
  return Math.sqrt((heightCm * weightKg) / 3600);
}

// TBW — Watson (1980): adults, sex-specific
export function tbwWatson(sex, age, heightCm, weightKg) {
  if (!heightCm || !weightKg) return 0;
  if (sex === 1) {
    return 2.447 - 0.09516 * age + 0.1074 * heightCm + 0.3362 * weightKg;
  }
  return -2.097 + 0.1069 * heightCm + 0.2466 * weightKg;
}

// TBW — Hume-Weyers (1971): adults, sex-specific
export function tbwHume(sex, heightCm, weightKg) {
  if (!heightCm || !weightKg) return 0;
  if (sex === 1) {
    return 0.194786 * heightCm + 0.296785 * weightKg - 14.012934;
  }
  return 0.344547 * heightCm + 0.183809 * weightKg - 35.270121;
}

export function computeTbw(formula, sex, age, heightCm, weightKg) {
  if (formula === "hume") return tbwHume(sex, heightCm, weightKg);
  return tbwWatson(sex, age, heightCm, weightKg);
}
