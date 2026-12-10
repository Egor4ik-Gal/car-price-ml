const form = document.querySelector("#car-form");
const brand = document.querySelector("#brand");
const model = document.querySelector("#model");
const modelList = document.querySelector("#model-list");
const resultCard = document.querySelector("#result");
const formError = document.querySelector("#form-error");
const questionForm = document.querySelector("#clarification");
const questionLabel = document.querySelector("#clarification-label");
const questionAnswer = document.querySelector("#clarification-answer");
const currency = document.querySelector("#result-currency");
const importPanel = document.querySelector("#import-panel");
const importForm = document.querySelector("#import-form");
const importResult = document.querySelector("#import-result");
const importError = document.querySelector("#import-error");
const resultTitle = document.querySelector("#result-title");
const price = document.querySelector("#price");
const priceRange = document.querySelector("#price-range");
const modelsByBrand = JSON.parse(document.querySelector("#catalog").textContent);
const priceFormat = new Intl.NumberFormat("ru-RU", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
});
const rubFormat = new Intl.NumberFormat("ru-RU", {
    style: "currency",
    currency: "RUB",
    maximumFractionDigits: 0,
});
let requestNumber = 0;
let questionField = "";
let prediction = null;
let importEstimate = null;
let importRequestNumber = 0;
let importRequested = false;

function showModels() {
    modelList.replaceChildren();
    model.disabled = brand.value === "";
    for (const name of modelsByBrand[brand.value] || []) {
        const option = document.createElement("option");
        option.value = name;
        modelList.append(option);
    }
}

function clearFeedback() {
    resultCard.hidden = true;
    questionForm.hidden = true;
    questionField = "";
    prediction = null;
    currency.checked = false;
    importPanel.hidden = true;
    if (importForm) {
        importForm.reset();
        clearImportFeedback();
    }
    for (const message of form.querySelectorAll(".error")) {
        message.textContent = "";
    }
    for (const field of form.querySelectorAll("[aria-invalid]")) {
        field.removeAttribute("aria-invalid");
    }
}

function clearImportFeedback() {
    importRequestNumber += 1;
    importRequested = false;
    importEstimate = null;
    importResult.hidden = true;
    importError.textContent = "";
}

function showPrice() {
    const inRubles = currency.checked;
    importPanel.hidden = !inRubles;
    const format = inRubles ? rubFormat : priceFormat;
    let amount;
    let range;
    if (inRubles) {
        resultTitle.textContent = "Учебная оценка ввоза в РФ";
        amount = importEstimate?.total_rub;
        range = importEstimate?.price_range;
    } else {
        resultTitle.textContent = prediction.estimator === "median"
            ? "Медиана выборки"
            : "Оценка цены объявления в США";
        amount = prediction.price_usd;
        range = prediction.price_range;
    }
    price.textContent = amount === undefined ? "—" : format.format(amount);
    priceRange.hidden = !range;
    if (range) {
        const lower = format.format(inRubles ? range.lower_rub : range.lower_usd);
        const upper = format.format(inRubles ? range.upper_rub : range.upper_usd);
        document.querySelector("#range-values").textContent = lower + " – " + upper;
    }
}

function showErrors(errors) {
    for (const [name, message] of Object.entries(errors)) {
        document.getElementById(name + "-error").textContent = message;
        form.elements.namedItem(name).setAttribute("aria-invalid", "true");
    }
    const firstError = form.querySelector("[aria-invalid]");
    if (firstError) {
        firstError.focus();
    }
}

brand.addEventListener("change", () => {
    model.value = "";
    showModels();
});

form.addEventListener("input", () => {
    // После изменения данных я больше не показываю ответ старого запроса.
    requestNumber += 1;
    clearFeedback();
});

form.addEventListener("submit", (event) => {
    event.preventDefault();
    requestPrediction();
});

questionForm.addEventListener("submit", (event) => {
    event.preventDefault();
    if (questionField) {
        form.elements.namedItem(questionField).value = questionAnswer.value;
        requestPrediction(true);
    }
});

currency.addEventListener("change", () => {
    showPrice();
    if (currency.checked && importForm && !importRequested) {
        importForm.requestSubmit();
    }
});

if (importForm) {
    importForm.addEventListener("input", () => {
        clearImportFeedback();
        showPrice();
    });
    importForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (!prediction) {
            return;
        }
        clearImportFeedback();
        showPrice();
        importRequested = true;
        const currentRequest = importRequestNumber;
        const fields = Object.fromEntries(new FormData(importForm));
        fields.price_usd = prediction.price_usd;
        fields.price_range = prediction.price_range;
        try {
            const response = await fetch(importForm.action, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(fields),
            });
            const result = await response.json();
            if (currentRequest !== importRequestNumber) {
                return;
            }
            if (!response.ok) {
                importError.textContent = result.message;
                return;
            }
            document.querySelector("#import-price").textContent = rubFormat.format(result.price_rub);
            document.querySelector("#import-fee").textContent = rubFormat.format(result.recycling_fee_rub);
            document.querySelector("#import-other").textContent = rubFormat.format(result.other_costs_rub);
            document.querySelector("#import-note").hidden = result.has_other_costs;
            importEstimate = result;
            importResult.hidden = false;
            showPrice();
        } catch {
            if (currentRequest === importRequestNumber) {
                importError.textContent = "Не удалось рассчитать ввоз. Попробуйте ещё раз.";
            }
        }
    });
}

async function requestPrediction(answeredQuestion = false) {
    const keepRubles = answeredQuestion && currency.checked;
    const expenses = answeredQuestion && importForm ? importForm.elements.other_costs_rub.value : "";
    clearFeedback();
    requestNumber += 1;
    const currentRequest = requestNumber;
    const numberErrors = {};
    for (const name of ["year", "mileage_km"]) {
        if (form.elements.namedItem(name).validity.badInput) {
            numberErrors[name] = "Введите целое число.";
        }
    }
    if (Object.keys(numberErrors).length > 0) {
        showErrors(numberErrors);
        return;
    }

    try {
        const response = await fetch(form.action, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(Object.fromEntries(new FormData(form))),
        });
        const result = await response.json();
        if (currentRequest !== requestNumber) {
            return;
        }

        if (!response.ok) {
            showErrors(result.errors || {});
            formError.textContent = result.message || "";
            return;
        }

        prediction = result;
        const defaults = [];
        if ("year" in result.defaults_used) {
            defaults.push("год " + result.defaults_used.year);
        }
        if ("mileage_km" in result.defaults_used) {
            defaults.push("пробег " + result.defaults_used.mileage_km.toLocaleString("ru-RU") + " км");
        }
        const defaultsUsed = document.querySelector("#defaults-used");
        defaultsUsed.textContent = "Для расчёта я взял " + defaults.join(" и ") + ".";
        defaultsUsed.hidden = defaults.length === 0;
        const warning = document.querySelector("#warning");
        warning.textContent = result.warning;
        warning.hidden = result.warning === "";
        if (!answeredQuestion) {
            // Если пропущены оба поля, сначала спрашиваю год.
            for (const field of ["year", "mileage_km"]) {
                if (field in result.defaults_used) {
                    questionField = field;
                    break;
                }
            }
        }
        if (questionField) {
            const input = form.elements.namedItem(questionField);
            questionLabel.textContent = questionField === "year"
                ? "Какой модельный год?"
                : "Какой пробег в километрах?";
            questionAnswer.min = input.min;
            questionAnswer.max = input.max;
            questionAnswer.value = "";
            questionForm.hidden = false;
        }
        currency.checked = keepRubles;
        showPrice();
        resultCard.hidden = false;
        if (importForm) {
            importForm.elements.other_costs_rub.value = expenses;
            if (keepRubles) {
                importForm.requestSubmit();
            }
        }
        if (answeredQuestion) {
            resultTitle.focus();
        }
    } catch {
        if (currentRequest === requestNumber) {
            formError.textContent = "Не удалось получить прогноз. Попробуйте ещё раз.";
        }
    }
}

showModels();
