document.addEventListener('DOMContentLoaded', () => {
    const dropArea = document.getElementById('drop-area');
    const fileInput = document.getElementById('file-input');
    const loader = document.getElementById('loader');
    const resultSection = document.getElementById('result-section');
    const originalImage = document.getElementById('original-image');
    const heatmapImage = document.getElementById('heatmap-image');
    const countDisplay = document.getElementById('count-display');
    const resetBtn = document.getElementById('reset-btn');

    // Drag and Drop Events
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropArea.addEventListener(eventName, highlight, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, unhighlight, false);
    });

    function highlight(e) {
        dropArea.classList.add('drag-active');
    }

    function unhighlight(e) {
        dropArea.classList.remove('drag-active');
    }

    dropArea.addEventListener('drop', handleDrop, false);

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    }

    // Click Upload
    dropArea.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', function() {
        handleFiles(this.files);
    });

    function handleFiles(files) {
        if (files.length > 0) {
            uploadFile(files[0]);
        }
    }

    function uploadFile(file) {
        // UI Reset
        dropArea.classList.add('hidden');
        resultSection.classList.add('hidden');
        loader.classList.remove('hidden');

        const formData = new FormData();
        formData.append('file', file);

        fetch('/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            if (data.error) {
                alert('Error: ' + data.error);
                location.reload(); // Simple error handling
                return;
            }
            
            // Update UI with results
            countDisplay.textContent = Math.round(data.count).toLocaleString();
            originalImage.src = data.image_url;
            heatmapImage.src = 'data:image/png;base64,' + data.heatmap;
            
            loader.classList.add('hidden');
            resultSection.classList.remove('hidden');
        })
        .catch(error => {
            console.error('Error:', error);
            alert('An error occurred during processing.');
            loader.classList.add('hidden');
            dropArea.classList.remove('hidden');
        });
    }

    resetBtn.addEventListener('click', () => {
        resultSection.classList.add('hidden');
        dropArea.classList.remove('hidden');
        fileInput.value = '';
        originalImage.src = '';
        heatmapImage.src = '';
        countDisplay.textContent = '0';
    });
});
