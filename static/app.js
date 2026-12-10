const form = document.querySelector("#car-form");
const brand = document.querySelector("#brand");
const model = document.querySelector("#model");
const modelList = document.querySelector("#model-list");
const resultCard = document.querySelector("#result");
const formError = document.querySelector("#form-error");
const questionForm = document.querySelector("#clarification");
const questionLabel = document.querySelector("#clarification-label");
const questionAnswer = document.querySelector("#clarification-answer");
const modelsByBrand = JSON.parse(document.querySelector("#catalog").textContent);
const priceFormat = new Intl.NumberFormat("ru-RU", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
});
let requestNumber = 0;
let questionField = "";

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
    for (const message of form.querySelectorAll(".error")) {
        message.textContent = "";
    }
    for (const field of form.querySelectorAll("[aria-invalid]")) {
        field.removeAttribute("aria-invalid");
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

async function requestPrediction(answeredQuestion = false) {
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

        const title = document.querySelector("#result-title");
        title.textContent = "Оценка цены объявления в США";
        if (result.estimator === "median") {
            title.textContent = "Медиана выборки";
        }
        document.querySelector("#price").textContent = priceFormat.format(result.price_usd);
        const priceRange = document.querySelector("#price-range");
        priceRange.hidden = !result.price_range;
        if (result.price_range) {
            const lower = priceFormat.format(result.price_range.lower_usd);
            const upper = priceFormat.format(result.price_range.upper_usd);
            document.querySelector("#range-values").textContent = lower + " – " + upper;
        }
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
        resultCard.hidden = false;
        if (answeredQuestion) {
            title.focus();
        }
    } catch {
        if (currentRequest === requestNumber) {
            formError.textContent = "Не удалось получить прогноз. Попробуйте ещё раз.";
        }
    }
}

showModels();
