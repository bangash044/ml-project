<?php
$allowed = ['http://localhost:4200', 'https://bangash044.github.io'];
$origin  = $_SERVER['HTTP_ORIGIN'] ?? '';

header('Content-Type: application/json');
if (in_array($origin, $allowed, true)) {
    header("Access-Control-Allow-Origin: $origin");
    header('Vary: Origin');
    header('Access-Control-Allow-Methods: POST, OPTIONS');
    header('Access-Control-Allow-Headers: Content-Type');
}

$method = $_SERVER['REQUEST_METHOD'];
$path   = parse_url($_SERVER['REQUEST_URI'], PHP_URL_PATH);

if ($method === 'OPTIONS') {
    http_response_code(204);
    exit;
}

if ($path === '/' && $method === 'GET') {
    echo json_encode(['message' => 'PHP backend is running']);
    exit;
}

if ($path === '/predict' && $method === 'POST') {
    $backend = getenv('BACKEND_URL') ?: 'http://backend:5000';

    $ch = curl_init($backend . '/predict');
    curl_setopt_array($ch, [
        CURLOPT_POST           => true,
        CURLOPT_POSTFIELDS     => file_get_contents('php://input'),
        CURLOPT_HTTPHEADER     => ['Content-Type: application/json'],
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_TIMEOUT        => 30,
    ]);
    $response = curl_exec($ch);

    if ($response === false) {
        http_response_code(502);
        echo json_encode(['error' => 'Model service unreachable']);
        exit;
    }

    http_response_code(curl_getinfo($ch, CURLINFO_RESPONSE_CODE));
    echo $response;
    exit;
}

http_response_code(404);
echo json_encode(['error' => 'Not found']);