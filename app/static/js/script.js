// =======================================================
// Credit Risk Prediction
// Frontend Script
// =======================================================

document.addEventListener("DOMContentLoaded", () => {

    // ===================================================
    // Animate Predict Button
    // ===================================================

    const form = document.querySelector("form");
    const button = document.querySelector(".predict-btn");

    if (form && button) {

        form.addEventListener("submit", () => {

            button.innerHTML = "Predicting...";

            button.disabled = true;

        });

    }


    // ===================================================
    // Animate Result Card
    // ===================================================

    const resultCard = document.querySelector(".result-card");

    if (resultCard) {

        resultCard.style.opacity = 0;

        resultCard.style.transform = "translateY(30px)";

        setTimeout(() => {

            resultCard.style.transition = "0.6s";

            resultCard.style.opacity = 1;

            resultCard.style.transform = "translateY(0px)";

        }, 200);

    }


    // ===================================================
    // Input Focus Animation
    // ===================================================

    const inputs = document.querySelectorAll("input, select");

    inputs.forEach(input => {

        input.addEventListener("focus", () => {

            input.style.transform = "scale(1.02)";

        });

        input.addEventListener("blur", () => {

            input.style.transform = "scale(1)";

        });

    });

});